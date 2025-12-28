# 한국어 역사 자료 자동 띄어쓰기 모델 (Korean Historical Spacing Model)

이 저장소는 1890년대부터 1950년대의 한국어 역사 자료(신문, 잡지 등)에 특화된 자동 띄어쓰기 모델의 추론(Inference) 코드와 학습된 모델 가중치를 포함하고 있습니다.

## 모델 소개 (Model Introduction)
- **아키텍처**: Character-level BiLSTM (Bidirectional Long Short-Term Memory)
- **성능**: F1 Score 93.58% (자체 구축 테스트셋 기준)
- **특징**: 딥러닝 기반으로 별도의 수작업 특징(Feature Engineering) 없이 문맥을 파악하여 띄어쓰기를 교정합니다.

## 설치 방법 (Installation)

1. 이 저장소를 다운로드하거나 클론합니다.
2. 필요한 Python 라이브러리를 설치합니다.
   ```bash
   pip install -r requirements.txt
   ```
   (주요 라이브러리: `torch`, `tqdm`)

## 사용 방법 (Usage)

### 1. 단일 문장 교정 (Single Sentence)
`src/inference.py`를 사용하여 터미널에서 바로 테스트할 수 있습니다.

```bash
python src/inference.py --text "아버지가방에들어가신다"
```
**결과:**
```
Input : 아버지가방에들어가신다
Output: 아버지가 방에 들어가신다
```

### 2. 폴더 단위 일괄 처리 (Batch Processing)
특정 폴더에 있는 수많은 텍스트 파일을 한 번에 변환하여, 폴더 구조를 유지한 채 저장하고 싶은 경우 `src/batch_inference.py`를 사용하거나 아래와 같이 Python 코드에서 호출하세요.

**Jupyter Notebook 예시:**

```python
import sys
# 소스 코드가 있는 경로 추가
sys.path.append('./src') 

from batch_inference import run_batch_inference

# 모델과 Vocab이 있는 경로 (기본값: ./models)
model_dir = './models' 

# 입력 데이터가 있는 폴더
input_folder = './raw_data'

# 결과가 저장될 폴더
output_folder = './corrected_data'

# 실행
run_batch_inference(input_folder, output_folder, model_dir=model_dir)
```

## 파일 구조 (File Structure)
```
.
├── models/
│   ├── best_model.pth    # 학습된 모델 가중치
│   └── vocab.pkl         # 단어/문자 사전 (Vocabulary)
├── src/
│   ├── model.py          # 모델 아키텍처 정의
│   ├── dataset.py        # 데이터셋 및 Vocab 클래스
│   ├── inference.py      # 단일 추론 스크립트
│   └── batch_inference.py# 배치 추론 스크립트
├── requirements.txt      # 의존성 파일
└── README.md             # 설명서
```

## 주의 사항
- 이 모델은 근대 한국어(1890~1950)에 최적화되어 있어, 현대 한국어와는 띄어쓰기 규범이 다를 수 있습니다.
- 입력 텍스트의 기존 공백은 모두 제거된 후 모델이 예측한 띄어쓰기가 적용됩니다.
