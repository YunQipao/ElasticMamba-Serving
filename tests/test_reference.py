import unittest
from dataclasses import replace

import numpy as np

from elasticmamba.planning import allocate
from elasticmamba.reference import Layout, Subspace, Tier, Weights, build, build_subspace, order_from_scores, silu


def fixture(seed, source):
    rng = np.random.default_rng(seed)

    def sample(*shape):
        return rng.normal(0, 0.45, size=shape).astype(np.float32)

    w, bc, h = source.width, source.bc_width, source.heads
    weight = Weights(sample(2*w + 2*bc + h, 9), sample(w + 2*bc, 4),
                     sample(w + 2*bc), sample(h), sample(h), sample(h),
                     1 + sample(w), sample(9, w))
    order = order_from_scores(sample(source.groups, h // source.groups),
                              sample(source.groups, source.state_dim))
    return weight, order, sample(3, 21, 9)


def dense_oracle(x, layout, weight, heads, states):
    """Dense projections and direct causal convolution, with an explicit SSM mask."""
    n, hdim, nh, ng = layout.state_dim, layout.head_dim, layout.heads, layout.groups
    batch, steps, _ = x.shape
    width, bc = layout.width, layout.bc_width
    gate, conv, dt = np.split(np.einsum("btd,fd->btf", x, weight.input_proj), [width, 2*width + 2*bc], axis=-1)
    padded = np.pad(conv, ((0, 0), (weight.conv.shape[1]-1, 0), (0, 0)))
    group = np.arange(nh) // (nh // ng)
    head_mask = np.isin(np.arange(nh), heads)
    state_mask = np.isin(np.arange(ng*n), states).reshape(ng, n)[group]
    state = np.zeros((batch, nh, hdim, n), np.float32)
    result = []
    for t in range(steps):
        window = padded[:, t:t+weight.conv.shape[1], :].transpose(0, 2, 1)
        v = silu((window * weight.conv).sum(-1) + weight.conv_bias)
        xx, b, c = np.split(v, [width, width + bc], axis=-1)
        xx = xx.reshape(batch, nh, hdim) * head_mask[:, None]
        b = b.reshape(batch, ng, n)[:, group] * state_mask
        c = c.reshape(batch, ng, n)[:, group]
        delta = np.logaddexp(0., dt[:, t] + weight.dt_bias)
        state = (np.exp(-delta * np.exp(weight.log_a))[..., None, None] * state
                 + delta[..., None, None] * xx[..., None] * b[:, :, None])
        y = ((state * c[:, :, None]).sum(-1) + xx * weight.skip[:, None]).reshape(batch, width)
        if weight.gate_first:
            y *= silu(gate[:, t])
        group_y = y.reshape(batch, weight.norm_groups, -1)
        kept = len(heads) * hdim // weight.norm_groups
        y = (group_y / np.sqrt((group_y ** 2).sum(-1, keepdims=True) / kept + 1e-5)).reshape(batch, width)
        y *= weight.norm
        if not weight.gate_first:
            y *= silu(gate[:, t])
        result.append(y @ weight.output_proj.T)
    return np.stack(result, axis=1), window, state


def metrics(got, expected):
    delta = got.astype(np.float64) - expected
    norm = np.linalg.norm(expected.astype(np.float64))
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "relative_l2": float(np.linalg.norm(delta) / norm) if norm else float(np.linalg.norm(delta)),
        "allclose": bool(np.allclose(got, expected, atol=.002, rtol=.0002)),
    }


def gate_rows():
    for seed in (14, 31, 188):
        for groups in (1, 2):
            source = Layout(8, 4, groups, 7)
            w, order, x = fixture(seed, source)
            w = replace(w, gate_first=seed != 31, norm_groups=groups if seed == 188 else 1)
            for label, heads, dim in (("full", 8, 7), ("compute", 6, 7),
                                       ("memory", 8, 4), ("balanced", 4, 4)):
                target = Layout(heads, 4, groups, dim)
                take_h, take_s = order.indices(source, target)
                tier = Tier(target, build(w, source, target, order))
                run = tier.start(len(x))
                logits = np.concatenate((run.prefill(x[:, :13]),
                                         np.stack([run.decode(t) for t in x[:, 13:].transpose(1, 0, 2)], axis=1)), axis=1)
                if label == "full":
                    native = Tier(source, w).start(len(x))
                    output = native.prefill(x)
                    conv, state = native.cache.conv, native.cache.ssm
                else:
                    output, conv, state = dense_oracle(x, source, w, take_h, take_s)
                ch = (take_h[:, None] * source.head_dim + np.arange(source.head_dim)).ravel()
                ci = np.r_[ch, source.width + take_s, source.width + source.bc_width + take_s]
                si = take_s.reshape(groups, dim) % source.state_dim
                dst_group = np.arange(heads) // (heads // groups)
                expected_ssm = np.take_along_axis(state[:, take_h], si[dst_group][None, :, None], axis=3)
                yield {
                    "seed": seed, "groups": groups, "tier": label,
                    "prefill_output": metrics(logits[:, :13], output[:, :13]),
                    "decode_output": metrics(logits[:, 13:], output[:, 13:]),
                    "conv_state": metrics(run.cache.conv, conv[:, ci]),
                    "ssm_state": metrics(run.cache.ssm, expected_ssm),
                    "cache_bytes": run.cache.conv.nbytes + run.cache.ssm.nbytes,
                    "weights_bytes": sum(v.nbytes for v in vars(tier.weights).values() if isinstance(v, np.ndarray)),
                }


class ReferenceTests(unittest.TestCase):
    def test_numeric_gates(self):
        for row in gate_rows():
            with self.subTest(seed=row["seed"], groups=row["groups"], tier=row["tier"]):
                for field in ("prefill_output", "decode_output", "conv_state", "ssm_state"):
                    self.assertTrue(row[field]["allclose"], row)
                    self.assertLessEqual(row[field]["relative_l2"], 2e-5, row)

    def test_negative_controls(self):
        layout = Layout(8, 4, 2, 7)
        weights, order, x = fixture(14, layout)
        tier = Tier(layout, build(weights, layout, layout, order))
        request = tier.start(len(x))
        self.assertEqual(request.prefill(x[:, :0]).shape, (len(x), 0, 9))
        request.prefill(x[:, :13])
        branch, missing_conv = tier.start(len(x), request), tier.start(len(x), request)
        missing_conv.cache.conv.fill(0)
        expected = branch.prefill(x[:, 13:])
        self.assertGreater(metrics(missing_conv.prefill(x[:, 13:]), expected)["relative_l2"], 2e-5)
        self.assertFalse(np.shares_memory(request.cache.ssm, branch.cache.ssm))
        with self.assertRaises(ValueError):
            Tier(layout, tier.weights).start(len(x), request)
        with self.assertRaises(ValueError):
            tier.start(len(x) + 1, request)
        invalid = replace(order, heads=((0, 1, 2, 4), order.heads[1]))
        with self.assertRaises(ValueError):
            build(weights, layout, layout, invalid)
        wrong = replace(tier.weights, dt_bias=weights.dt_bias)
        wrong_result = Tier(layout, wrong).start(len(x)).prefill(x)
        self.assertGreater(metrics(wrong_result[:, 13:], expected)["relative_l2"], 2e-5)

    def test_fixed_post_conv_dual_basis(self):
        layout = Layout(8, 4, 2, 7)
        weights, order, x = fixture(14, layout)
        rng = np.random.default_rng(27)
        # A nonorthogonal dual pair catches an accidental use of the write basis on both paths.
        identity = np.broadcast_to(np.eye(7, dtype=np.float32), (2, 7, 7))
        q = (identity + rng.normal(0, .12, size=(2, 7, 7))).astype(np.float32)
        dual = np.linalg.inv(q).transpose(0, 2, 1)
        basis = Subspace(q, dual)
        wide = build_subspace(weights, layout, layout, order, basis).start(len(x))
        native = Tier(layout, weights).start(len(x))
        self.assertLessEqual(metrics(wide.prefill(x), native.prefill(x))["relative_l2"], 2e-5)
        h, _ = order.indices(layout, layout)
        group = np.arange(layout.heads) // (layout.heads // layout.groups)
        rotated = np.einsum("bhpn,hnk->bhpk", native.cache.ssm[:, h], q[group])
        self.assertLessEqual(metrics(wide.cache.ssm, rotated)["relative_l2"], 2e-5)
        narrow = build_subspace(weights, layout, Layout(8, 4, 2, 4), order, basis).start(len(x))
        narrow.prefill(x)
        self.assertEqual(narrow.cache.conv.nbytes, wide.cache.conv.nbytes)
        self.assertLess(narrow.cache.ssm.nbytes, wide.cache.ssm.nbytes)
        self.assertLessEqual(metrics(narrow.cache.ssm, rotated[..., :4])["relative_l2"], 2e-5)
        with self.assertRaises(ValueError):
            build_subspace(weights, layout, layout, order, Subspace(q, q))

    def test_allocation_and_prefix_nesting(self):
        scores = [[5, 4, 3], [9, 8, 7], [1, 0, 0]]
        allocations = [allocate(scores, budget, anchors=[0]) for budget in range(5, 10)]
        self.assertEqual(allocations, [(3, 1, 1), (3, 2, 1), (3, 3, 1), (3, 3, 2), (3, 3, 3)])
        with self.assertRaises(ValueError):
            allocate(scores, 4, anchors=[0])
        source = Layout(8, 4, 2, 7)
        _, order, _ = fixture(14, source)
        for left, right in zip(((2, 1), (4, 2), (6, 4)), ((4, 2), (6, 4), (8, 7))):
            for a, b in zip(order.indices(source, Layout(left[0], 4, 2, left[1])),
                            order.indices(source, Layout(right[0], 4, 2, right[1]))):
                np.testing.assert_array_equal(a.reshape(2, -1), b.reshape(2, -1)[:, :a.size//2])


if __name__ == "__main__":
    unittest.main()
