"""服务器论文仓库同步脚本的交付检查。"""

from pathlib import Path
import unittest


class Phase1ServerCloneScriptTest(unittest.TestCase):
    """检查服务器脚本覆盖全部仓库，并保持可重复执行与非破坏性。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取待交付脚本，供各项静态测试共享。"""
        project_root = Path(__file__).resolve().parents[1]
        cls.script_path = project_root / "scripts" / "server" / "clone_phase1_repositories.sh"
        cls.script = cls.script_path.read_text(encoding="utf-8")

    def test_all_required_repositories_are_listed(self) -> None:
        """九个外部仓库必须全部出现在一键同步脚本中。"""
        repository_names = (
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
        for repository_name in repository_names:
            with self.subTest(repository=repository_name):
                self.assertIn(repository_name, self.script)

    def test_adapted_repositories_use_experiment_branch(self) -> None:
        """除保持官方版本的 NCC 外，适配仓库应使用统一实验分支。"""
        self.assertIn('ADAPTATION_BRANCH="261206-mafstsp-adaptation"', self.script)
        self.assertIn("https://github.com/jokofa/NCC.git", self.script)
        self.assertRegex(self.script, r"NCC\s+\\\n\s+https://github\.com/jokofa/NCC\.git\s+\\\n\s+master")

    def test_large_artifacts_are_excluded_from_initial_checkout(self) -> None:
        """初次部署只同步代码，避免权重和无关 NCO 项目拖慢服务器拉取。"""
        required_patterns = (
            "!/pretrained/",
            "!/**/checkpoints/",
            "single_objective/DPN-minmaxVRP-master",
            "single_objective/UDC-Large-scale-CO-master",
        )
        for pattern in required_patterns:
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, self.script)

    def test_script_is_repeatable_and_non_destructive(self) -> None:
        """已有仓库应被跳过，脚本不得删除或强制重置服务器文件。"""
        self.assertIn('[[ -d "${destination}/.git" ]]', self.script)
        self.assertNotIn("rm -rf", self.script)
        self.assertNotIn("reset --hard", self.script)


if __name__ == "__main__":
    unittest.main()
