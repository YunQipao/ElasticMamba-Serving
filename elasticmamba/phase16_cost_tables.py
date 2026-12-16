"""Tables for the two isolated, independently gated screens."""
from .phase16_stats import read
from pathlib import Path

D=Path('research/phase16/evidence')


def main():
    rows=['# 单进程参考测量，单位 ms、MiB 及位置/秒','',
          '每臂单独进程，128 输入与 32 个固定后续位置，三轮中位数。尖峰、工作区及模型复制包含范围见主文。吞吐按 batch×32 / 完整耗时。','',
          '|实现|模型|B|路径|缓存 B/条|预填充至首 logits|每步|请求|位置/秒|运行峰值 MiB|reserved MiB|',
          '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,data in read(D/'packed.json').items():
        if not data['timing']:continue
        for x in data['timing']:
            if not x['gate'] or any(data['contenders']) or not all(data['gates']):continue
            for mode in ['eager','graph']:
                r=x[mode]
                rows.append(f"|Packed|{name}|{x['b']}|{mode}|{x['cache']}|{r['ttft_ms']:.3f}|"
                            f"{r['tpot_ms']:.3f}|{r['request_ms']:.2f}|{r['rate']:.1f}|"
                            f"{x['timed_peak']/2**20:.1f}|{x['reserved']/2**20:.1f}|")
    for name,x in read(D/'profile.json').items():
        if any(x['contenders']):continue
        rows.append(f"|Reference|{name.split('_')[1]} {x['k']}|{x['b']}|{x['mode']}|{sum(x['payload'])}|"
                    f"{x['ms'][2]:.3f}|{x['ms'][3]:.3f}|{x['ms'][4]:.2f}|{x['fixed_positions_per_sec']:.1f}|"
                    f"{x['peak']/2**20:.1f}|{x['reserved']/2**20:.1f}|")
    (D/'measurements.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    main()
