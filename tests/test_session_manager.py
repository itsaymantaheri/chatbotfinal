import os
import tempfile
import unittest

from ui.state.session import Message, SessionManager


class SessionManagerTests(unittest.TestCase):
    def test_add_message_persists_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SessionManager(history_dir=tmpdir)
            conversation = manager.new_conversation()
            manager.add_message(conversation.id, Message(role="user", content="Bonjour"))
            manager.add_message(
                conversation.id,
                Message(role="assistant", content="Salut", agent="normal"),
            )

            reloaded = SessionManager(history_dir=tmpdir)
            saved = reloaded.get_conversation(conversation.id)

            self.assertIsNotNone(saved)
            self.assertEqual(len(saved.messages), 2)
            self.assertEqual(saved.messages[0].content, "Bonjour")
            self.assertEqual(saved.messages[1].agent, "normal")

    def test_delete_conversation_removes_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SessionManager(history_dir=tmpdir)
            conversation = manager.new_conversation()
            file_path = os.path.join(tmpdir, f"{conversation.id}.json")

            self.assertTrue(os.path.exists(file_path))
            self.assertTrue(manager.delete_conversation(conversation.id))
            self.assertFalse(os.path.exists(file_path))


if __name__ == "__main__":
    unittest.main()
