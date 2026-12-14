"""离线迁移校验清单跨平台行尾兼容性的独立测试。"""

from pathlib import Path
import unittest


class Phase1OfflineChecksumLineEndingsTest(unittest.TestCase):
    """确保 Windows 生成的校验清单能在 Linux 服务器直接使用。"""

    def test_restore_script_normalizes_crlf_checksum_file(self) -> None:
        """检测到 CRLF 时应生成 Linux 行尾副本，再调用 sha256sum。"""

        project_root = Path(__file__).resolve().parents[1]
        script = (
            project_root / "scripts" / "server" / "restore_phase1_sources_offline.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("grep -q $'\\r$'", script)
        self.assertIn("tr -d '\\r'", script)
        self.assertIn(".SHA256SUMS.linux", script)
        self.assertIn('sha256sum --check "${checksum_name}"', script)


if __name__ == "__main__":
    unittest.main()
