import os
import unittest

from config import settings


class ProjectSetupTests(unittest.TestCase):
    def test_repository_paths_exist(self):
        self.assertTrue(os.path.isdir(settings.DATA_DIR))
        self.assertTrue(os.path.isdir(settings.KNOWLEDGE_BASE_DIR))
        self.assertTrue(os.path.isdir(settings.DOCUMENTS_DIR))

    def test_primary_dataset_exists(self):
        self.assertTrue(os.path.exists(settings.APF_DATA_PATH))

    def test_runtime_directory_helper_is_idempotent(self):
        settings.ensure_runtime_directories()
        settings.ensure_runtime_directories()
        self.assertTrue(os.path.isdir(settings.CHARTS_DIR))
        self.assertTrue(os.path.isdir(settings.LOGS_DIR))


if __name__ == "__main__":
    unittest.main()
