import asyncio
import os
import logging
from concurrent.futures import ThreadPoolExecutor


class IntentService:
    def __init__(self):
        self.model = None
        self.executor = None

    def _load_model(self):
        import torch
        from intent_classifier import IntentClassifier

        threads = int(os.getenv("SLM_THREADS", "6"))
        torch.set_num_threads(threads)
        return IntentClassifier(device="cpu")

    async def start(self):
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="slm",
        )
        try:
            loop = asyncio.get_running_loop()
            self.model = await loop.run_in_executor(
                self.executor, self._load_model
            )
        except Exception:
            await self.stop()
            raise

        logging.getLogger(__name__).info(
            "Intent classifier initialized"
        )

    async def classify(self, text: str, speaker: str):
        if speaker != "client":
            return None

        if not text.strip():
            return "other"

        if self.model is None:
            raise RuntimeError("Intent classifier is not initialized")

        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            self.executor,
            self.model.classify,
            text,
        )

    async def stop(self):
        if self.executor is not None:
            await asyncio.to_thread(
                self.executor.shutdown, wait=True
            )
        self.executor = None
        self.model = None


intent_service = IntentService()
