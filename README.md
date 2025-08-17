# 🏆 AI Mathematical Olympiad Progress Prize 2 Solution

## 📋 대회 개요

### 대회 소개
AI Mathematical Olympiad (AIMO) Progress Prize 2는 수학 올림피아드 수준의 문제를 AI로 해결하는 것을 목표로 하는 Kaggle 대회입니다. 

- **대회 기간**: 2024년 10월 18일 ~ 2025년 4월 2일
- **목표**: LaTeX 형식으로 작성된 복잡한 수학 문제를 해결하는 AI 모델 개발
- **평가 지표**: 정답 일치율 (Exact Match Accuracy)
- **상금**: $10M 펀드 중 일부

### 주요 특징
- 110개의 수학 문제 (대수, 조합론, 기하학, 정수론)
- 국가 올림피아드 수준의 난이도
- AI에게 특히 어려운 문제들로 구성 ("AI-hard")
- 모든 답은 0-999 사이의 정수 (solution mod 1000)
- 테스트 데이터 오염 방지를 위한 새로운 문제 사용

## 🚀 솔루션 접근법

### 핵심 방법론: rStar-Math 알고리즘 변형

본 솔루션은 Microsoft의 [rStar](https://github.com/microsoft/rStar) 논문과 구현을 기반으로, 수학 문제 해결에 특화된 변형을 적용했습니다.

#### 1. **모델 아키텍처**
- **Base Model**: DeepSeek-R1 Distilled Qwen-7B (AWQ 양자화)
- **Reward Model**: Value Head를 추가한 커스텀 보상 모델
- **추론 최적화**: vLLM 활용

#### 2. **rStar 알고리즘 구성 요소**

##### 2.1 Monte Carlo Tree Search (MCTS)
- 수학적 추론 과정을 트리 구조로 탐색
- UCB(Upper Confidence Bound) 기반 노드 선택
- Q-value 기반 최적 경로 탐색

##### 2.2 Self-Evolution
- MCTS 데이터를 활용한 모델 자체 개선
- Reward Model을 통한 Q-value 업데이트
- Visit count 기반 신뢰도 가중치

##### 2.3 Supervised Fine-Tuning (SFT)
- QLoRA (Quantized Low-Rank Adaptation) 적용
- 메모리 효율적인 4-bit 양자화 학습
- CosineanealingLR 스케줄러 사용

#### 3. **추론 파이프라인**
```
문제 입력 → 다중 시퀀스 생성 (MAX_NUM_SEQS) → 배치 추론 → 답변 추출 → 검증 → 최종 답안 (mod 1000)
```

## 📁 프로젝트 구조

```
AIMO-2-Solution/
│
├── README.md                   # 프로젝트 설명서
├── requirements.txt            # 의존성 패키지
│
├── src/
│   ├── __init__.py
│   ├── config.py              # 설정 파일
│   ├── data_preparation.py    # 데이터 전처리
│   ├── model_architecture.py  # 모델 구조 정의
│   ├── reward_model.py        # Reward Model 구현
│   ├── rstar_search.py        # rStar 알고리즘 구현
│   ├── training.py            # 학습 로직
│   ├── inference.py           # 추론 파이프라인
│   └── utils.py               # 유틸리티 함수
│
├── notebooks/
│   └── submission.ipynb       # Kaggle 제출용 노트북
│
└── experiments/
    ├── mcts_visualization.py  # MCTS 트리 시각화
    └── performance_analysis.py # 성능 분석

```

## 🛠️ 설치 및 실행

### 환경 설정

```bash
# 1. 저장소 클론
git clone https://github.com/shaun0927/AIMO-2-Solution.git
cd AIMO-2-Solution

# 2. 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 의존성 설치
pip install -r requirements.txt
```

### 학습 실행

```bash
# Reward Model 학습
python src/reward_model.py --config configs/reward_config.yaml

# SFT 학습
python src/training.py --config configs/sft_config.yaml
```

### 추론 실행

```bash
# 단일 문제 추론
python src/inference.py --question "Your math problem in LaTeX"

# 배치 추론
python src/inference.py --input_file problems.csv --output_file solutions.csv
```

## 📊 실험 결과

### 성능 지표
- **Public Leaderboard**: 상세 점수 (업데이트 예정)
- **Private Leaderboard**: 최종 평가 후 공개

### 주요 개선사항
1. **MCTS 깊이 최적화**: 평균 5-7 depth에서 최적 성능
2. **배치 크기 조정**: GPU 메모리에 따른 동적 조정
3. **시간 제한 관리**: 30분 제한 내 효율적 추론

## 🔍 핵심 인사이트

### 1. 수학 문제 특화 전략
- **단계별 추론**: 복잡한 문제를 작은 단계로 분해
- **다양한 접근법 시도**: 여러 해결 경로 동시 탐색
- **자기 검증**: 생성된 답안의 일관성 검증

### 2. 모델 최적화
- **양자화 활용**: AWQ 4-bit 양자화로 메모리 효율 극대화
- **LoRA 적용**: 파라미터 효율적 fine-tuning
- **배치 처리**: vLLM을 통한 효율적 배치 추론

### 3. 데이터 증강
- **Self-Evolution**: MCTS 탐색 결과를 학습 데이터로 활용
- **난이도 조절**: 문제 난이도에 따른 가중치 조정

## 🤝 기여 및 참고자료

### 주요 참고자료
- [rStar-Math Paper](https://arxiv.org/abs/2501.04519)
- [Microsoft rStar GitHub](https://github.com/microsoft/rStar)
- [DeepSeek-R1 Model](https://huggingface.co/deepseek-ai/DeepSeek-R1)

### 라이선스
MIT License

### 연락처
- GitHub: [@shaun0927](https://github.com/shaun0927)
- Email: [your-email@example.com]

---

**Note**: 이 솔루션은 AIMO Progress Prize 2 대회를 위해 개발되었으며, 수학적 추론 능력 향상을 위한 연구 목적으로 공개됩니다.