"""血糖边界和本地真实索引测试。在项目根目录运行。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from agent.agent import (
    KNOWLEDGE_FILES, KNOWLEDGE_NAME, KNOWLEDGE_REVISION, MODEL_FILES, MODEL_NAME, MODEL_REVISION, QUERY_PREFIX,
    BigramGuidelineRetriever, GuidelineRetriever, check_glucose, ensure_knowledge_index, load_embedding_model
)


class GlucoseTests(unittest.TestCase):
    def test_fasting_boundaries(self):
        for value, expected in [(3.89, "低血糖风险"), (3.9, "正常"), (6.09, "正常"), (6.1, "空腹血糖受损"), (6.99, "空腹血糖受损"), (7.0, "达到糖尿病诊断阈值")]:
            with self.subTest(value=value):
                result = check_glucose({"fasting_glucose": value})
                self.assertIn(expected, result["空腹血糖"])
                self.assertIn("中国糖尿病防治指南（2024版）", result["note"])
                self.assertIn("复查", result["note"])

    def test_ogtt_and_hba1c(self):
        for value, expected in [(7.79, "正常"), (7.8, "糖耐量减低"), (11.09, "糖耐量减低"), (11.1, "达到糖尿病诊断阈值")]:
            with self.subTest(value=value):
                self.assertIn(expected, check_glucose({"ogtt_2h": value})["OGTT 2 小时血糖"])
        self.assertIn("未达到诊断阈值", check_glucose({"hba1c": 6.49})["糖化血红蛋白"])
        self.assertIn("达到糖尿病诊断阈值", check_glucose({"hba1c": 6.5})["糖化血红蛋白"])

    def test_missing_measurements(self):
        self.assertEqual(check_glucose({"fasting_glucose": None, "ogtt_2h": None, "hba1c": None}), check_glucose({}))
        self.assertIn("result", check_glucose({}))
        self.assertNotIn("空腹血糖", check_glucose({"fasting_glucose": None, "ogtt_2h": 8.0}))


class DownloadTests(unittest.TestCase):
    def test_initial_download_and_offline_reuse(self):
        with TemporaryDirectory() as tmp, patch("agent.agent.snapshot_download", return_value=tmp) as download, patch("sentence_transformers.SentenceTransformer"):
            folder = Path(tmp) / "knowledge"
            for name in KNOWLEDGE_FILES:
                (Path(tmp) / name).write_bytes(name.encode())
            ensure_knowledge_index(folder)
            download.assert_called_once_with(KNOWLEDGE_NAME, repo_type="dataset", revision=KNOWLEDGE_REVISION, allow_patterns=KNOWLEDGE_FILES)
            for name in KNOWLEDGE_FILES:
                self.assertEqual((folder / name).read_bytes(), name.encode())

            model = folder / "models" / MODEL_NAME.split("/")[1]
            load_embedding_model(folder)
            download.assert_called_with(MODEL_NAME, revision=MODEL_REVISION, allow_patterns=MODEL_FILES, local_dir=model)
            for name in MODEL_FILES:
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            download.reset_mock()
            ensure_knowledge_index(folder)
            load_embedding_model(folder)
            download.assert_not_called()

    def test_partial_custom_index_is_not_overwritten(self):
        with TemporaryDirectory() as tmp, patch("agent.agent.snapshot_download", return_value=tmp):
            folder = Path(tmp) / "knowledge"
            folder.mkdir()
            (folder / "chunks.json").write_bytes(b"custom")
            (Path(tmp) / "chunks.json").write_bytes(b"published")
            with self.assertRaisesRegex(ValueError, "本地知识库不完整"):
                ensure_knowledge_index(folder)
            self.assertEqual((folder / "chunks.json").read_bytes(), b"custom")
            self.assertFalse((folder / "embeddings.npy").exists())


class RetrieverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = Path("knowledge/models") / MODEL_NAME.split("/")[1]
        if not all((Path("knowledge") / name).is_file() for name in KNOWLEDGE_FILES) or not all((model / name).is_file() for name in MODEL_FILES):
            raise unittest.SkipTest("本地索引或模型尚未下载，请先运行 08_run_web_app.py 或 07_eval_retriever.py。")
        cls.bigram = BigramGuidelineRetriever("knowledge/chunks.json")
        cls.vector = GuidelineRetriever("knowledge")

    def test_index_alignment(self):
        meta = json.loads(Path("knowledge/index_meta.json").read_bytes())
        self.assertEqual(self.vector.chunks, self.bigram.chunks)
        self.assertEqual(meta["chunk_count"], len(self.vector.chunks))
        self.assertEqual(self.vector.embeddings.shape, (len(self.vector.chunks), 512))
        self.assertEqual(self.vector.embeddings.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(self.vector.embeddings, axis=1), 1, atol=1e-6)

    def test_results(self):
        for retriever in [self.bigram, self.vector]:
            with self.subTest(method=type(retriever).__name__):
                hits = retriever.search("糖尿病患者运动", top_k=3)
                self.assertEqual(len(hits), 3)
                self.assertEqual(len({hit["id"] for hit in hits}), 3)
                self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])
                self.assertGreaterEqual(hits[1]["score"], hits[2]["score"])
                for hit in hits:
                    self.assertIsInstance(hit["score"], float)
                    self.assertTrue(all(hit[key] for key in ("id", "topic", "title", "text", "source", "pages", "pdf_file")))
                json.dumps(hits, allow_nan=False)
                self.assertEqual(retriever.search(" ", top_k=3), [])
                self.assertEqual(retriever.search("膳食", top_k=0), [])

    def test_bigram_coverage(self):
        hits = self.bigram.search("空腹 血糖", top_k=1)
        self.assertEqual(hits[0]["score"], 1.0)
        self.assertIn("空腹血糖", hits[0]["text"])
        self.assertEqual(self.bigram.search("xyzzy", top_k=3), [])

    def test_query_instruction_and_passage_encoding(self):
        query = "成年人的作息要怎样安排"
        texts = [self.vector.chunks[i]["text"] for i in (0, -1)]
        encoded = self.vector.model.encode([QUERY_PREFIX + query, *texts], normalize_embeddings=True, show_progress_bar=False)
        np.testing.assert_allclose(encoded[1:], self.vector.embeddings[[0, -1]], atol=1e-5)
        scores = self.vector.embeddings @ encoded[0]
        hit = self.vector.search(query, top_k=1)[0]
        self.assertEqual(hit["id"], self.vector.chunks[scores.argmax()]["id"])
        self.assertAlmostEqual(hit["score"], scores.max().item(), places=5)
