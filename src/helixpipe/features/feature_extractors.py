# 文件: src/helixpipe/features/feature_extractors.py (重构后)

from typing import Any, Union

import torch
from transformers import AutoModel, AutoTokenizer, EsmModel

from helixpipe.typing import SMILES, AppConfig, FeatureDict, NodeType, ProteinSequence

from .base_extractor import BaseFeatureExtractor  # 导入我们的新基类


# --- ESM 蛋白质特征提取器 ---
class EsmFeatureExtractor(BaseFeatureExtractor):
    def _load_model_and_tokenizer(self) -> tuple:
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = EsmModel.from_pretrained(self.model_name)
        return model, tokenizer

    def _prepare_batch_input(
        self, tokenizer: Any, batch_data: list[ProteinSequence]
    ) -> Any:
        return tokenizer(
            batch_data,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        ).to(self.device)

    def _run_model_inference(self, model: Any, inputs: Any) -> Any:
        return model(**inputs)

    def _postprocess_batch_output(
        self, outputs: Any, inputs: Any
    ) -> list[torch.Tensor]:
        token_representations = outputs.last_hidden_state
        embeddings = []
        for i in range(token_representations.size(0)):
            attention_mask = inputs["attention_mask"][i]
            true_token_reprs = token_representations[i][attention_mask == 1][1:-1]
            sequence_level_repr = true_token_reprs.mean(dim=0)
            embeddings.append(sequence_level_repr)
        return embeddings


# --- ChemBERTa 分子特征提取器 ---
class ChembertaFeatureExtractor(BaseFeatureExtractor):
    def _load_model_and_tokenizer(self) -> tuple:
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name)
        return model, tokenizer

    def _prepare_batch_input(self, tokenizer: Any, batch_data: list[SMILES]) -> Any:
        return tokenizer(
            batch_data,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=128,
        ).to(self.device)

    def _run_model_inference(self, model: Any, inputs: Any) -> Any:
        return model(**inputs)

    def _postprocess_batch_output(
        self, outputs: Any, inputs: Any
    ) -> list[torch.Tensor]:
        # ChemBERTa 直接使用 [CLS] token 的输出
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        return [emb for emb in cls_embeddings]  # 转换为列表


# --- 高阶分派函数 ---
def extract_features(
    node_type: NodeType,
    config: AppConfig,
    device: Union[str, torch.device],
    **kwargs: Any,
) -> FeatureDict:
    """一个高阶函数，根据 node_type 动态选择并运行正确的提取器。"""
    extractor: BaseFeatureExtractor
    if node_type == "protein":
        extractor = EsmFeatureExtractor(node_type, config, device)
        return extractor.extract(**kwargs)
    elif node_type == "molecule":
        extractor = ChembertaFeatureExtractor(node_type, config, device)
        return extractor.extract(**kwargs)
    else:
        raise ValueError(f"Unknown entity type for feature extraction: {node_type}")
