"""十套论文独立环境迁移入口的静态交付测试。"""

from pathlib import Path
import unittest


class Phase1IndependentEnvironmentMigrationTest(unittest.TestCase):
    """验证新服务器迁移入口的覆盖范围、隔离性和断点续跑设计。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取迁移脚本；输入为空，输出为各测试共享的 UTF-8 文本。"""

        project_root = Path(__file__).resolve().parents[1]
        cls.script_path = (
            project_root
            / "scripts"
            / "server"
            / "migrate_phase1_independent_environments.sh"
        )
        cls.script = cls.script_path.read_text(encoding="utf-8")

    def test_all_ten_methods_are_migrated_independently(self) -> None:
        """十种论文方法必须逐项调用原独立环境安装器。"""

        expected_methods = (
            "deepmdv",
            "filmmed",
            "glop",
            "hlgp",
            "md_mta",
            "ncc",
            "dpn",
            "udc",
            "parco",
            "rrnco",
        )
        self.assertIn(f"METHODS=({' '.join(expected_methods)})", self.script)
        self.assertIn('create_phase1_environments.sh" "${method_key}"', self.script)

    def test_task_condarc_does_not_modify_global_conda_configuration(self) -> None:
        """任务应绕开失效镜像，但不能更改租赁服务器的全局 Conda 配置。"""

        self.assertIn("https://repo.anaconda.com/pkgs/main", self.script)
        self.assertIn("https://conda.anaconda.org", self.script)
        self.assertIn('CONDARC="${TASK_CONDARC}"', self.script)
        self.assertNotIn("conda config", self.script)
        self.assertNotIn('TASK_CONDARC="/root/.condarc"', self.script)
        self.assertNotIn('> "/root/.condarc"', self.script)

    def test_migration_is_resumable_and_keeps_per_method_logs(self) -> None:
        """失败方法必须可单独定位，重跑时由原安装器的完成标记跳过成功项。"""

        self.assertIn('tee "${LOG_ROOT}/${method_key}.log"', self.script)
        self.assertIn("environments.failed.txt", self.script)
        self.assertIn('failures+=("${method_key}")', self.script)
        self.assertNotIn("rm -rf", self.script)
        self.assertNotIn("reset --hard", self.script)

    def test_large_pip_artifacts_use_a_shared_cache(self) -> None:
        """PARCO 与 RRNCO 等环境的大型公共轮子应由迁移任务共享缓存。"""

        self.assertIn("PHASE1_PIP_CACHE_DIR", self.script)
        self.assertIn("PIP_CACHE_ROOT", self.script)


if __name__ == "__main__":
    unittest.main()
