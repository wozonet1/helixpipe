# 文件: src/helixpipe/analysis/scripts/build_name_cid_map.py

import argparse
import gzip
import os
import pickle as pkl
import tempfile
import time
from pathlib import Path

from tqdm import tqdm

# --- 配置 ---
# PubChem同义词源文件路径 (根据您的项目结构)
SOURCE_SYNONYM_FILE = Path("data/assets/CID-Synonym-filtered.gz")

# 我们希望生成的本地映射文件的输出路径
OUTPUT_MAP_FILE = Path("data/cache/ids/pubchem_name_to_cid.pkl")


def build_map(
    source_synonym_file: Path = SOURCE_SYNONYM_FILE,
    output_map_file: Path = OUTPUT_MAP_FILE,
) -> None:
    """
    解析PubChem的同义词文件，构建一个 name -> cid 的映射字典。
    注意：这是一个耗时且消耗内存的操作，但只需运行一次。
    """
    print("--- [PubChem Mapper Builder] Starting ---")
    if not source_synonym_file.exists():
        raise FileNotFoundError(
            f"PubChem synonym file not found at '{source_synonym_file}'."
        )

    # 确保输出目录存在
    output_map_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"--> Parsing '{source_synonym_file}'... This will take a long time.")

    name_to_cid = {}
    start_time = time.time()

    # 使用流式读取，避免将几十GB的文件一次性读入内存
    with gzip.open(source_synonym_file, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="   - Processing lines", unit=" lines"):
            try:
                cid_str, name = line.strip().split("\t")
                # 使用小写名称作为键，以实现不区分大小写的查找
                # 我们只为每个名称存储第一个遇到的CID，这足够满足我们的需求
                if name.lower() not in name_to_cid:
                    name_to_cid[name.lower()] = int(cid_str)
            except ValueError:
                # 忽略格式不正确的行
                continue

    end_time = time.time()
    print(f"\n--> Parsing complete in {end_time - start_time:.2f} seconds.")
    print(f"--> Found {len(name_to_cid)} unique names.")

    print(f"--> Saving map to '{output_map_file}'...")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_map_file.name}.", dir=output_map_file.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("wb") as f:
            pkl.dump(name_to_cid, f)
        temporary_path.replace(output_map_file)
    finally:
        temporary_path.unlink(missing_ok=True)

    print("✅ --- [PubChem Mapper Builder] Finished successfully! ---")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the PubChem name-to-CID map")
    parser.add_argument("--source", type=Path, default=SOURCE_SYNONYM_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_MAP_FILE)
    args = parser.parse_args()
    build_map(args.source, args.output)


if __name__ == "__main__":
    main()
