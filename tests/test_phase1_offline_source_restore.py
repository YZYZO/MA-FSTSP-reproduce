"""第一阶段论文源码离线恢复脚本的独立静态测试。"""

from pathlib import Path
import unittest


class Phase1OfflineSourceRestoreTest(unittest.TestCase):
    """验证无 GitHub 条件下的源码恢复范围和非破坏性。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取离线恢复脚本；输入为空，输出为测试共享文本。"""

        project_root = Path(__file__).resolve().parents[1]
        cls.script_path = (
            project_root / "scripts" / "server" / "restore_phase1_sources_offline.sh"
        )
        cls.script = cls.script_path.read_text(encoding="utf-8")

    def test_all_nine_external_repositories_are_restored(self) -> None:
        """DPN 与 UDC 共用仓库后，离线包应准确覆盖九个源码目录。"""

        expected = (
            "DeepMDV",
            "FiLMMeD",
            "GLOP",
            "hlgp_cvrp",
            "MD_MTA",
            "NCC",
            "NCO_code",
            "parco",
            "real-routing-nco",
        )
        self.assertIn(f"REPOSITORIES=({' '.join(expected)})", self.script)

    def test_main_repository_is_updated_from_local_bundle(self) -> None:
        """主仓库更新必须来自本地 bundle，而不是再次访问 GitHub。"""

        self.assertIn("MA-FSTSP-reproduce-261214-ten-env.bundle", self.script)
        self.assertIn('git -C "${MAIN_REPOSITORY}" fetch "${MAIN_BUNDLE}"', self.script)
        self.assertIn("merge --ff-only", self.script)
        self.assertNotIn("github.com", self.script.lower())

    def test_restore_checks_integrity_and_does_not_overwrite_unknown_directories(self) -> None:
        """归档应先校验完整性，目标非空时不得覆盖已有文件。"""

        self.assertIn("sha256sum --check", self.script)
        self.assertIn(".phase1_offline_source_ready", self.script)
        self.assertIn("目标目录非空", self.script)
        self.assertNotIn("rm -rf", self.script)
        self.assertNotIn("reset --hard", self.script)


if __name__ == "__main__":
    unittest.main()
