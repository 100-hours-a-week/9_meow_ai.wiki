
### 1. AWS LLM API: OPENAI GPT4o-mini
```
**특징**:
- Multi-modal LLM
- Langchain과 multi prompting 기법을 활용하여 입력된 텍스트를 원하는 타입의 값으로 변환
- 평균 지연 시간: 250ms 

**병목 요소**:
- 외부 API 호출로 인한 네트워크 지연 발생
- multi-prompting 과정에서의 복잡한 연산으로 인한 지연 발생

**최적화 방안**: 
- 프롬프트 캐싱 및 병렬처리를 활용하여 불필요한 처리를 줄이고 지연시간을 줄임
- API 호출 캐싱을 통해 네트워크 지연을 최소화
- multi-prompting 로직을 최적화하여 연산량을 줄임

**성능 개선 기대**:
- 평균 지연 시간: 150ms 이하로 감소
- 평균 처리량: 8 requests/sec 이상으로 증가
```

### 2. GCP CPU(GPU): unsloth/Llama-3.2-3B-Instruct-GGUF(llama.cpp)
```
**특징**:
- Text generation model
- Llama-3.2-3B-Instruct-GGUF: Llama 모델을 LLM API를 활용하여 얻은 다량의 데이터를 파인튜닝하여 게시글 포스팅에 사용
- 기존 모델을 llama.cpp로 변환하고 양자화하여 CPU에서도 동작하면서 비슷한 성능을 내도록 함
- OPENAI API(MVP model)을 통해서 만들어진 문장-변환된 문장 쌍을 모델에 supervised 파인튜닝
- 평균 지연 시간: 150ms

**병목 요소**:
- GPU 메모리 부족 시 지연 시간 증가
- 모델 크기로 인한 연산량 증가

**최적화 방안**:
- GPU 가속을 활용하거나 양자화 수준을 조절
- 모델 양자화(quantization)를 통해 모델 크기를 줄이고 연산 속도를 향상
- 배치처리를 통하여 처리량을 향상

**성능 개선 기대**:
- 평균 지연 시간: 80ms 이하로 감소
- 평균 처리량: 15 requests/sec 이상으로 증가
```

### 3. GCP CPU: gogamza/kobart-base-v2
```
**특징**:
- 실시간 채팅을 구현하기 위해 BART를 한국어 문서로 파인튜닝한 kobart 모델 사용 (text-to-text model)

**병목 요소**:
- CPU 연산 능력의 한계로 인한 처리량 저하
- 모델의 복잡성으로 인한 연산 시간 증가

**최적화 방안**:
- 추가적인 양자화를 통해 모델의 크기를 줄임
- 배치 처리를 통해 여러 입력을 동시에 처리

**성능 개선 기대**:
- 평균 지연 시간: 200ms 이하로 감소
- 평균 처리량: 5 requests/sec 이상으로 증가
```

### 4. AWS CPU: llama.cpp, kobart
```
**특징**:
- GCP에서 작업한 두 모델을 AWS로 옮기고 에러를 수정하는 과정이 필요

**병목 요소**:
- CPU 자원 한계로 인한 처리량 저하
- llama.cpp, kobart 라이브러리 연산으로 인한 지연

**최적화 방안**:
- 작업 부하에 맞는 최적의 인스턴스 유형 선택
- 모델 양자화, 모델 경량화 실시
- llama.cpp, kobart 라이브러리 최적화를 통하여 연산 효율을 향상

**성능 개선 기대**:
- 평균 지연 시간: 100~300ms 감소
- 평균 처리량: 4~10 requests/sec 증가
```