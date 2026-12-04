"""Create small synthetic input tables so the data-processing steps can be run without
the restricted source data. Values are generic placeholders, not real records.

Usage: python tests/make_synthetic_data.py [--out DIR] [--force]

By default the tables are written to data/raw/. Existing files are never overwritten unless
--force is given, so real input tables placed there are safe.
"""
import argparse
import itertools
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(0)

factors = ["보행자", "이륜차", "자전거", "승용차"]
situations = ["횡단중", "차도통행중", "측면직각충돌", "추돌"]
violations = ["중앙선침범", "신호위반", "불법유턴", "안전거리미확보"]
cms = ["중앙분리대 설치", "보행자방호울타리 설치", "유턴금지 표지 설치", "신호현시 조정",
       "미끄럼방지포장", "정지선 이설", "시선유도봉 설치", "적색포장 설치"]
problems = ["무단횡단 빈번", "불법유턴 빈발", "대향차량 상충 위험", "신호등 시인성 미흡",
            "내리막 추돌 위험", "우회전부 보행안전 미흡", "교차로 내 차량 유도시설 미흡", "정지선 횡단보도 인접"]
roads = ["교차로", "단일로", "횡단보도"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"), help="output directory")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()
    RAW = Path(args.out)
    existing = [n for n in ("cosas_chain", "case_dictionary", "cosas_rules", "seoul_records")
                if (RAW / f"{n}.xlsx").exists()]
    if existing and not args.force:
        raise SystemExit(f"{RAW} already contains {', '.join(n + '.xlsx' for n in existing)}; "
                         "choose another --out directory or pass --force.")
    RAW.mkdir(parents=True, exist_ok=True)
    chain = [
        {"사고_요인_코드": f, "사고_유형_코드_사고상황": s, "법규_위반_코드": v, "대응책": rng.choice(cms)}
        for f, s, v in itertools.product(factors, situations, violations) if rng.random() < 0.5
    ]
    pd.DataFrame(chain).to_excel(RAW / "cosas_chain.xlsx", index=False)

    cases = [{"Keyword": p, "Countermeasure": c, "Road": rng.choice(roads)}
             for p in problems for c in rng.sample(cms, 2)]
    pd.DataFrame(cases).to_excel(RAW / "case_dictionary.xlsx", index=False)

    rules = []
    for t in range(30):
        base = {"type_id": f"T{t:03d}", "road_type": rng.choice(["국도", "지방도", "특별광역시도"]),
                "accident_object": rng.choice(["차대차", "차대사람", "차량단독"]),
                "accident_situation": rng.choice(situations), "law_violation": rng.choice(violations),
                "accident_factor": rng.choice(["", "야간", "고령 피해자"])}
        for cat in ["geometry", "facility", "operation"]:
            for c in rng.sample(cms, 2):
                rules.append({**base, "countermeasure": c, "category": cat})
    pd.DataFrame(rules).to_excel(RAW / "cosas_rules.xlsx", index=False)

    seoul = [{"site_id": f"S{i:02d}", "problem": p, "countermeasure": rng.choice(cms)} for i, p in enumerate(problems)]
    pd.DataFrame(seoul).to_excel(RAW / "seoul_records.xlsx", index=False)
    print(f"synthetic tables written to {RAW}")


if __name__ == "__main__":
    main()
