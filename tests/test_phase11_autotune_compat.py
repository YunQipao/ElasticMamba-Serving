import unittest
from unittest.mock import patch

from elasticmamba.inherited.autotune_compat import legacy_autotune_configs


class LegacyAutotuneTest(unittest.TestCase):
    def test_ordinary_branch_preserves_config_identity(self):
        configs = [object(), object()]
        with patch.dict('os.environ', {'MAMBA_DETERMINISTIC': '0'}):
            self.assertIs(legacy_autotune_configs(configs), configs)

    def test_unsupported_deterministic_branch_is_rejected(self):
        with patch.dict('os.environ', {'MAMBA_DETERMINISTIC': '1'}):
            with self.assertRaises(RuntimeError):
                legacy_autotune_configs([object()])


if __name__ == '__main__':
    unittest.main()
