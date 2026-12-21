# T2: `arXiv:2604.03903` 공개 코드 확인 기록

- **확인 일시:** 2026-12-21
- **대상 논문:** Alfarano, Saxena, Wenger, Charton, & Lauter (2026), *"Improving ML Attacks on LWE with Data Repetition and Stepwise Regression"* (`arXiv:2604.03903v1`)
- **확인 결과:** **공개 코드 없음 (No public code for `2604.03903`).**

## 확인 근거 (사실만 기록)
1. `https://arxiv.org/html/2604.03903v1` 전체 HTML에서 추출된 `github.com` 링크는 `arXiv/html_feedback`, `brucemiller/LaTeXML` 두 건뿐이며, 저자 저장소 링크가 존재하지 않는다.
2. 웹 검색으로 연결되는 `https://github.com/facebookresearch/LWE-benchmarking` (최근 push: `2026-08-11T20:14:07Z`)은 선행 논문인 **`ePrint 2024/1229` (IEEE S&P 2025, *"Benchmarking Attacks on Learning with Errors"*)** 의 저장소로, 포함 구현은 `uSVP`, `SALSA`, `Cool&Cruel`, `Dual Hybrid MitM` 4종뿐이며 `2604.03903`의 Dual Stepwise Regression(Alg. 1) 및 반복 학습 코드는 포함되어 있지 않다.
3. `facebookresearch` GitHub 조직의 최근 업데이트 저장소 목록에도 `2604.03903` 대응 저장소가 확인되지 않았다.

## 지시서 T2 절차에 따른 조치
- "없으면 이 작업은 '공개 코드 없음'으로 종료하고 로그에 적는다. 임의로 재구현해서 대신하지 않는다." 규칙에 따라 **`exp1_baseline_reproduction.csv`는 생성하지 않고 T2를 종료**한다.
