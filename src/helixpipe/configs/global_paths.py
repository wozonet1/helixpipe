# 文件: src/configs/global_paths.py

from dataclasses import dataclass


@dataclass
class GlobalPathsConfig:
    # 兼容旧配置的统一数据根。未显式拆分读写目录时，行为保持不变。
    data_root: str = "data"

    # 外部拥有、主要按只读方式消费的真实数据根。raw source files 从这里读取。
    source_root: str = "${global_paths.data_root}"

    # 当前工作区拥有的可写数据根。规范化缓存、processed 和实验产物写到这里。
    workspace_root: str = "${global_paths.data_root}"

    cache_root: str = "${global_paths.workspace_root}/cache"
    features_cache_dir: str = "${global_paths.cache_root}/features"
    ids_cache_dir: str = "${global_paths.cache_root}/ids"
    assets_dir: str = "${global_paths.source_root}/assets"
