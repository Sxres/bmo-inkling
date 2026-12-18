from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memory import BmoMemoryStore, extract_memory_facts


class TestSqliteMemoryStore(unittest.TestCase):
    def test_natural_fact_extraction_and_slots(self) -> None:
        self.assertEqual(
            extract_memory_facts("my name is Dragos"),
            [("name", "The user's name is Dragos")],
        )
        self.assertEqual(
            extract_memory_facts("i have a cat named Mochi"),
            [("pet:cat", "The user has a cat named Mochi")],
        )
        self.assertEqual(
            extract_memory_facts("my favorite snack is ramen"),
            [("favorite:snack", "The user's favorite snack is ramen")],
        )
        self.assertEqual(
            extract_memory_facts("i'm building a raspberry pi BMO body"),
            [("project", "The user is working on a raspberry pi BMO body")],
        )
        self.assertEqual(
            extract_memory_facts("remember that I hate waking up early"),
            [(None, "I hate waking up early")],
        )
        # Questions must not save bogus facts.
        self.assertEqual(
            extract_memory_facts("remember when we talked about fish?"), []
        )
        self.assertEqual(extract_memory_facts("what is my favorite snack?"), [])

    def test_slot_upsert_replaces_existing_fact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = BmoMemoryStore(Path(tmp))
            _ = store.maybe_extract_memory("my name is Dragos")
            _ = store.maybe_extract_memory("my favorite snack is ramen")
            _ = store.maybe_extract_memory("my favorite snack is tacos")
            self.assertEqual(
                store.load_memories(),
                [
                    "The user's name is Dragos",
                    "The user's favorite snack is tacos",
                ],
            )
            _ = store.delete_memory(0)
            self.assertEqual(
                store.load_memories(),
                ["The user's favorite snack is tacos"],
            )

    def test_legacy_jsonl_and_json_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            _ = (mem_dir / "history.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "ts": "4:37 PM",
                                "role": "user",
                                "text": "can u fish bmo",
                                "face": None,
                                "prop": None,
                            }
                        ),
                        json.dumps(
                            {
                                "ts": "4:37 PM",
                                "role": "assistant",
                                "text": "I can fish! I never catch anything, but I have never fished without hope.",
                                "face": "proud",
                                "prop": None,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            _ = (mem_dir / "bmo_memories.json").write_text(
                json.dumps(["The user's name is Dragos"]),
                encoding="utf-8",
            )

            store = BmoMemoryStore(mem_dir)
            self.assertEqual(store.load_memories(), ["The user's name is Dragos"])
            history = store.load_history()
            self.assertEqual(len(history), 2)
            self.assertEqual(history[1].face, "proud")

            # Re-opening should not duplicate migrated rows.
            store2 = BmoMemoryStore(mem_dir)
            self.assertEqual(store2.total_message_count(), 2)
            self.assertEqual(len(store2.load_memories()), 1)

    def test_fts5_episodic_recall_and_session_archiving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = BmoMemoryStore(Path(tmp))
            _ = store.append_turn(
                "can u fish bmo",
                "I can fish! I never catch anything, but I have never fished without hope.",
                "proud",
                None,
            )
            _ = store.append_turn(
                "whatre you up to bmo",
                "I was watching the ants on your notebook. They had a parade!",
                "excited",
                None,
            )
            _ = store.append_turn(
                "hello bmo",
                "Hi! I was just stretching my face.",
                "happy",
                None,
            )

            # Exclude the last 4 messages (2 recent turns) -> only the older fishing turn matches.
            hits = store.recall_episodic("do you like fishing?", exclude_recent=4)
            self.assertEqual(len(hits), 1)
            self.assertIn("never fished without hope", hits[0].bmo_text)

            # Stopword-only greetings should not inject irrelevant episodic noise.
            self.assertEqual(store.recall_episodic("hey bmo whats up lol"), [])

            # Clearing history starts a fresh active session, but archived turns stay searchable.
            store.clear_history()
            self.assertEqual(store.load_history(), [])
            archived_hits = store.recall_episodic("tell me about the ants parade again")
            self.assertEqual(len(archived_hits), 1)
            self.assertIn("ants on your notebook", archived_hits[0].bmo_text)


if __name__ == "__main__":
    _ = unittest.main()
