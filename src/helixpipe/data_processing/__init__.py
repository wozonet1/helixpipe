# src/helixpipe/data_processing/__init__.py
from . import datasets, services

# 从下一层的 'datasets' 模块中，导入所有具体的 Processor 类
from .datasets import (
    BaseProcessor,
)

# 从下一层的 'services' 模块中，导入最常用、最高阶的服务
from .services import (
    BackgroundLeakageFilter,
    DataSplitter,
    EvaluableLabelSplitter,
    HeteroGraphBuilder,
    IDMapper,
    InteractionStore,
    LabelGenerator,
    SelectorExecutor,
    StructureProvider,
    TaskRecordPartitioner,
    filter_molecules_by_properties,
    validate_and_filter_entities,
)

__all__ = [
    # 顶层服务
    "IDMapper",
    "InteractionStore",
    "SelectorExecutor",
    "DataSplitter",
    "EvaluableLabelSplitter",
    "BackgroundLeakageFilter",
    "TaskRecordPartitioner",
    "HeteroGraphBuilder",
    "StructureProvider",
    "LabelGenerator",
    # 顶层函数
    "filter_molecules_by_properties",
    "validate_and_filter_entities",
    # 基类
    "BaseProcessor",
    # 子模块
    "datasets",
    "services",
]
