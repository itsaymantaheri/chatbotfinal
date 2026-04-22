import os
import tempfile
import unittest
from unittest.mock import patch

import server


class ServerSessionIsolationTests(unittest.TestCase):
    def setUp(self):
        server._session_managers.clear()
        server._orchestrators.clear()

    def tearDown(self):
        server._session_managers.clear()
        server._orchestrators.clear()

    def test_extract_chart_path_accepts_project_relative_chart(self):
        chart_dir = os.path.join(server.PROJECT_ROOT, "charts")
        os.makedirs(chart_dir, exist_ok=True)
        chart_path = os.path.join(chart_dir, "unit_test_chart.html")

        with open(chart_path, "w", encoding="utf-8") as handle:
            handle.write("<html></html>")

        try:
            resolved = server.extract_chart_path("📊 Chart: charts/unit_test_chart.html")
            self.assertEqual(resolved, chart_path)
        finally:
            if os.path.exists(chart_path):
                os.remove(chart_path)

    def test_conversation_lists_are_isolated_per_browser_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            def history_dir(session_id):
                return os.path.join(tmpdir, session_id)

            with patch.object(server, "_get_history_dir", side_effect=history_dir):
                client_a = server.app.test_client()
                client_b = server.app.test_client()

                response_a = client_a.post("/api/conversations")
                response_b = client_b.post("/api/conversations")

                self.assertEqual(response_a.status_code, 200)
                self.assertEqual(response_b.status_code, 200)

                list_a = client_a.get("/api/conversations").get_json()
                list_b = client_b.get("/api/conversations").get_json()

                self.assertEqual(len(list_a), 1)
                self.assertEqual(len(list_b), 1)
                self.assertNotEqual(list_a[0]["id"], list_b[0]["id"])


if __name__ == "__main__":
    unittest.main()
