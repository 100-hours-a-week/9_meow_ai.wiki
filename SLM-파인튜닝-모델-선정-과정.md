# 파인튜닝 시험 결과 문서

본 문서는 총 7개의 모델에 대한 파인튜닝 시험을 바탕으로, 사용한 데이터셋, 프론프트 구성, 파인튜닝 방식, 베이스 모델 정보, 최종 성능 비교 결과를 정리합니다.

---

## 1. 파인튜닝 데이터셋

- **데이터셋 구조**

    ```json
    {"content": "낮잠자고 있는데 누가 자꾸 귀찮게 나를 깨워.", "emotion": "happy", "post_type": "cat", "transformed_content": "🐾 냐하! 낮잠 자는데 누가 자꾸 귀찮게 깨우는 거냐옹!"}
    {"content": "졸린데 방이 너무 밝아서 침대아래로 얼른 숨었다", "emotion": "happy", "post_type": "cat", "transformed_content": "졸린데 방이 너무 밝다냥... 얼른 침대 아래로 숨어야겠다옹!"}
    {"content": "오늘은 출근해서 열심히 공부하고 개발했다.", "emotion": "happy", "post_type": "cat", "transformed_content": "오늘은 냐옹! 출근해서 열심히 공부하고 개발했다냥!"}
    ```

- **학습 데이터**
    - `total`: 1063개
    - `cat`: 615개
    - `dog`: 448개

    ```json
    ✅ 감정 분포 (post_type별):
    emotion    angry  curious  grumpy  happy  normal  sad
    post_type                                            
    cat           69       61      75    197     143   70
    dog           73       55      59     93     113   55
    ```

- **검증 데이터**
    - 테스트 데이터 셋 (동물 별 6개 - 각 감정)

        ```python
        test_sets = [
            # 🐱 고양이 말투
            {"content": "오늘은 그냥 조용히 누워 있었어. 아무 일도 없지만 기분은 괜찮았어.", "emotion": "normal", "post_type": "cat"},
            {"content": "햇살이 따뜻해서 괜히 기분이 좋다! 카테부도 얼마 안남았구나...", "emotion": "happy", "post_type": "cat"},
            {"content": "ㅋㅋㅋㅋㅋ 개발 잘 하고 싶다.", "emotion": "curious", "post_type": "cat"},
            {"content": "출근 안하고 싶다... 집에 있고 싶다...", "emotion": "sad", "post_type": "cat"},
            {"content": "노는 것도 재미없고 아무것도 하기 싫은 날이야. 어디 개웃긴 뭐 없나? ", "emotion": "grumpy", "post_type": "cat"},
            {"content": "지금 장난해? ㅠㅠ", "emotion": "angry", "post_type": "cat"},
        
            # 🐶 강아지 말투
            {"content": "오늘은 그냥 조용히 누워 있었어. 아무 일도 없지만 기분은 괜찮았어.", "emotion": "normal", "post_type": "dog"},
            {"content": "햇살이 따뜻해서 괜히 기분이 좋다! 카테부도 얼마 안남았구나...", "emotion": "happy", "post_type": "dog"},
            {"content": "ㅋㅋㅋㅋㅋ 개발 잘 하고 싶다.", "emotion": "curious", "post_type": "dog"},
            {"content": "출근 안하고 싶다... 집에 있고 싶다...", "emotion": "sad", "post_type": "dog"},
            {"content": "노는 것도 재미없고 아무것도 하기 싫은 날이야. 어디 개웃긴 뭐 없나? ", "emotion": "grumpy", "post_type": "dog"},
            {"content": "지금 장난해? ㅠㅠ", "emotion": "angry", "post_type": "dog"}
        ]
        ```

- **데이터 특정 요약**:
    - SNS 문체 스킬로 구성
    - 감정(emotion)과 동물 유형(post_type)에 따라 문체가 다르다.

---

## 2. 베이스 모델 정보

- 기본 정보

    | 모델명 | 파라미터 수 | 특화 영역 | 최대 토큰 길이 | 장점 요약 |
    | --- | --- | --- | --- | --- |
    | HyperCLOVAX-SEED-1.5B | 1.5B | 한국어 | 2048 | 한국어 문장 이해 강점 |
    | Qwen2.5-7B-Instruct | 7B | 다국어+지시형 | 4096 | 인스트러션 기반 튜닝 원가 |
    | mistralai/Mistral-7B-v0.3 | 7B | 영문 지시형 + 범용 | 32,768 | 고성능 reasoning, 긴 context 지원 |
    | kakaocorp/kanana-1.5-2.1b-instruct-2505 | 2.1B | 한국어 + 지시형 튜닝 | 4096 | 한국어 명령형 문장 처리에 특화, 경량 모델 대비 성능 우수 |

- 모델별 권장 템플릿 유형

    | 모델명 | LangChain 템플릿 유형 | 권장 포맷 구조 | 템플릿 예시 | 주의사항 |
    | --- | --- | --- | --- | --- |
    | **HyperCLOVAX-SEED-1.5B** | `PromptTemplate` | 지시문 + 입력 구조 (`### Instruction:` 등) | `### Instruction:\n감정에 따라 문장을 말투 변환하세요.\n\n### Input:\n문장: {content}\n감정: {emotion}\n유형: {post_type}\n\n### Response:\n` | system 역할 분리 없음, 단일 프롬프트 문자열 구성 |
    | **Qwen2.5-7B-Instruct** | `ChatPromptTemplate` | ChatML 포맷 (역할 지정이 중요) | `SystemMessage(content="너는 친절한 말투 변환 어시스턴트야.")\nHumanMessage(content="문장: {content}\n감정: {emotion}\n유형: {post_type}")` | 반드시 `<...>`를 사용해야 한다 |
    | **Mistral-7B-Instruct v0.3** | `PromptTemplate` 또는 `ChatPromptTemplate` | [INST] ... [/INST] 포맷 | `"[INST] 문장: {content}, 감정: {emotion}, 유형: {post_type} [/INST]"` | `Mistral` 계열 Instruct 모델은 반드시 `[INST]` 템플릿 구조가 있어야 함 |
    | **Kanana 2.1B Instruct** | `PromptTemplate` | 대화 형태 포맷 (`### User:` / `### Assistant:`) | `"### User:\n문장: {content}, 감정: {emotion}, 유형: {post_type}\n### Assistant:\n"` | 프롬프트 내부에서 역할을 명시적으로 `###`로 구분 |

---

## 3. 프론프트 구성

- **기존 템플릿**

    ```python
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    import torch
    import time
    # -----------------------------------------------------------
    # ✅ dtype 문자열을 torch dtype으로 매핑
    # -----------------------------------------------------------
    def get_dtype_from_string(dtype_str):
        if dtype_str == "fp32":
            return torch.float32
        elif dtype_str == "fp16":
            return torch.float16
        elif dtype_str == "bf16":
            return torch.bfloat16
        return None  # nf4, 8bit 등은 BitsAndBytesConfig 사용
    
    # -----------------------------------------------------------
    # ✅ 모델 로딩 함수
    # -----------------------------------------------------------
    def load_model_by_key(key):
        if key not in model_registry:
            raise ValueError(f"❌ model_registry에 '{key}'가 정의되어 있지 않습니다.")
    
        entry = model_registry[key]
        base = entry["base"]
        model_type = entry["type"]
        adapter = entry.get("adapter", base)  # adapter가 없으면 base 자체
    
        tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=True)
    
        if model_type == "FullFT":
            model = AutoModelForCausalLM.from_pretrained(
                base,
                torch_dtype=entry.get("dtype", torch.float32),
                trust_remote_code=True
            ).to(DEVICE)
    
        elif model_type == "LoRA":
            base_model = AutoModelForCausalLM.from_pretrained(
                base,
                torch_dtype=entry["dtype"],
                device_map="auto",
                trust_remote_code=True
            )
            model = PeftModel.from_pretrained(base_model, adapter)
    
        elif model_type == "QLoRA":
            base_model = AutoModelForCausalLM.from_pretrained(
                base,
                device_map="auto",
                quantization_config=entry["quant_config"],
                trust_remote_code=True
            )
            model = PeftModel.from_pretrained(base_model, adapter)
    
        else:
            raise ValueError(f"알 수 없는 모델 타입: {model_type}")
    
        model.eval()
        return tokenizer, model
    
    # -----------------------------------------------------------
    # ✅ 동물/감정별 프롬프트 설정
    # -----------------------------------------------------------
    animal_style_guide = {
        "cat": "고양이 말투는 '~냐옹', '~이다냥', '~다냥', '~댜옹', '~다먀' 같은 어미를 사용하고, 장난스럽고 귀엽게 표현해줘.",
        "dog": "강아지 말투는 '~다멍', '~냐왈', '~냐멍', '~다왈', '~다개', '~요멍' 같은 어미를 사용하고, 활기차고 신난 말투로 바꿔줘."
    }
    
    emotion_style_guide = {
        "normal": "기본 지시사항을 따라 말투를 바꿔줘. 이모지는 하나만 사용해.",
        "happy": "밝고 들뜬 말투로 바꿔줘. 사랑스럽거나 기쁜 이모지를 하나만 사용해.",
        "curious": "킁킁거리거나 신기해하는 말투로 바꿔줘. 호기심 많은 표현과 의문형을 포함해줘. 이모지는 하나만 사용해.",
        "sad": "풀이 죽은 말투로 바꿔줘. 축 처지는 어미와 슬픈 이모지를 하나만 써.",
        "grumpy": "고집 있고 시큰둥한 말투로 바꿔줘. 무심하고 퉁명스러운 느낌을 담고, 이모지는 하나만 써.",
        "angry": "짜증 나고 까칠한 말투로 바꿔줘. 공격적이고 거친 어미를 사용하고, 화난 이모지를 써.",
    }
    
    # -----------------------------------------------------------
    # ✅ 후처리 텍스트 설정
    # -----------------------------------------------------------
    cutoff_keywords = [
        # 뉴스 및 기사 관련
        "제목", "내용", "기자", "보도", "기사", "속보", "[기고]", "[특파원]", "[사설]",
    
        # 외부 출처 및 미디어 링크
        "유튜브", "youtube.com", "영상", "출처", "출연진", "사진=연합뉴스",
    
        # 시스템 정보 및 오류 메시지
        "Traceback", "KeyError", "Exception", "⏱️", "소요 시간:", ">>>",
    
        # 출력 노이즈/형식
        "[입력]", "[출력]", "[결과]", "
    ", "===",
    
        # 텍스트 오류 및 혼동
        "【", "】", "※", "※참고", "(1)", "(2)",
    
        # 말투 혼용 제거
        "멍! 냐옹!", "냐옹! 멍!", "냐냥! 멍냥!", "멍냥!",
    
        # 인위적 감정 삽입/설명 방지
        "(슬픔)", "(기쁨)", "(분노)", "(놀람)", "(궁금)",
    ]
    
    # -----------------------------------------------------------
    # ✅ 추론 함수
    # -----------------------------------------------------------
    def generate_response(tokenizer, model, content, emotion, post_type, max_length=200):
        if model_registry[key]["type"] == "FullFT":
            # 학습 데이터 형태 기반 프롬프트 작성
            prompt = (
                f"### Task: Transform the tone and style of the sentence.\n"
                f"### Rules:\n"
                f"1. Rewrite the sentence naturally to match the given emotion and animal tone (cat or dog).\n"
                f"2. The core meaning must remain unchanged.\n"
                f"3. Use only one appropriate emoji for the entire output.\n"
                f"4. The output must be written in **Korean**.\n"
                f"5. For cat tone, use endings like '~냥', '~냐옹', etc. For dog tone, use endings like '~멍', '~다개', etc.\n"
                f"6. Avoid explanations, parentheses, or line breaks. Return **only one sentence or a short paragraph**.\n\n"
                f"### [content]:\n{content}\n"
                f"### [emotion]:\n{emotion}\n"
                f"### [post_type]:\n{post_type}\n\n"
                f"### [transformed_content]:"
            )
        elif model_registry[key]["type"] == "LoRA" or model_registry[key]["type"] == "QLoRA":
            # 자연어 기반 프롬프트 구성
            prompt = (
                f"너는 '{post_type}'의 말투와 문체로 감정을 반영하여 문장을 바꾸는 변환기야.\n"
                f"---\n"
                f"[말투 가이드: {post_type}]\n{animal_style_guide[post_type]}\n\n"
                f"[감정 상태: {emotion}]\n{emotion_style_guide[emotion]}\n"
                f"---\n"
                f"[작성 규칙]\n"
                f"1. 문장은 반드시 한국어로 작성하고 {post_type}의 말투와 감정을 표현해야 해.\n"
                f"2. 출력은 최대 200자 이내로 작성해. 너무 길면 중간에 끊어질 수 있어.\n"
                f"3. 줄바꿈 없이 자연스럽게 이어지는 문장으로 구성해.\n"
                f"4. {animal_style_guide[post_type]}\n"
                f"5. 이모지는 하나만 사용하며, 괄호나 해설은 절대 쓰지 마.\n"
                f"---\n"
                f"[입력 문장]\n{content}\n"
                f"[출력]:"
            )
    
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        # 생성 파라미터 (이상 출력 방지용 설정 포함)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=1
            )
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
        # 모델 타입별로 분기하여 출력 후처리
        model_type = model_registry[key]["type"]
        if model_type == "fullFT":
            result = decoded.split("[transformed_content]:")[-1].strip()
        else:  # LoRA 또는 QLoRA
            result = decoded.split("[출력]:")[-1].strip()
    
        # # 불필요한 문장 제거
        # for keyword in cutoff_keywords:
        #     if keyword in result:
        #         result = result.split(keyword)[0].strip()
    
        # 첫 문단 추출
        result = result.strip().split("\n")[0]
    
        return result
    
    # -----------------------------------------------------------
    # ✅ 테스트 실행 함수
    # -----------------------------------------------------------
    def run_test(key, test_data):
        start = time.time()
        response = generate_response(tokenizer, model,
                                     test_data["content"],
                                     test_data["emotion"],
                                     test_data["post_type"])
        end = time.time()
        print(f"입력: {test_data}")
        print(f"출력: {response}")
        print(f"⏱️ 소요 시간: {round(end - start, 3)}초")
        print("-" * 40)
        return tokenizer, model
    ```

- **프론프트 템플릿 라우터(Instruction 기반)**:

    > ✅ *"이 모델은 베이스 모델에 맞춰 권장되는 프롬프트 형식을 따릅니다."*
    
    - 감정별 추가 프롬프트

        ```python
        # -----------------------------------------------------------
        # ✅ 동물/감정별 프롬프트 설정
        # -----------------------------------------------------------
        animal_style_guide = {
            "cat": "고양이 말투는 '~냐옹', '~이다냥', '~다냥', '~댜옹', '~다먀' 같은 어미를 사용하고, 장난스럽고 귀엽게 표현해줘.",
            "dog": "강아지 말투는 '~다멍', '~냐왈', '~냐멍', '~다왈', '~다개', '~요멍' 같은 어미를 사용하고, 활기차고 신난 말투로 바꿔줘."
        }
        
        emotion_style_guide = {
            "normal": "기본 지시사항을 따라 말투를 바꿔줘. 이모지는 하나만 사용해.",
            "happy": "밝고 들뜬 말투로 바꿔줘. 사랑스럽거나 기쁜 이모지를 하나만 사용해.",
            "curious": "킁킁거리거나 신기해하는 말투로 바꿔줘. 호기심 많은 표현과 의문형을 포함해줘. 이모지는 하나만 사용해.",
            "sad": "풀이 죽은 말투로 바꿔줘. 축 처지는 어미와 슬픈 이모지를 하나만 써.",
            "grumpy": "고집 있고 시큰둥한 말투로 바꿔줘. 무심하고 퉁명스러운 느낌을 담고, 이모지는 하나만 써.",
            "angry": "짜증 나고 까칠한 말투로 바꿔줘. 공격적이고 거친 어미를 사용하고, 화난 이모지를 써.",
        }
        ```

    - 프롬프트 코드

        ```python
        from langchain.prompts import PromptTemplate, ChatPromptTemplate
        from langchain.schema import SystemMessage, HumanMessage
        
        class PromptRouter:
            def __init__(self, model_name: str):
                self.model_name = model_name.lower()
        
            def get_prompt(self, content: str, emotion: str, post_type: str) -> str:
                if "qwen" in self.model_name:
                    return self._qwen_template(content, emotion, post_type)
                elif "mistral" in self.model_name:
                    return self._mistral_template(content, emotion, post_type)
                elif "kanana" in self.model_name:
                    return self._kanana_template(content, emotion, post_type)
                elif "clovax" in self.model_name:
                    return self._clovax_template(content, emotion, post_type)
                else:
                    raise ValueError(f"❌ Unrecognized model name: {self.model_name}")
        
            def _qwen_template(self, content, emotion, post_type):
                return ChatPromptTemplate.from_messages([
                    SystemMessage(content="너는 말투 변환 전문가야. 감정과 유형에 맞춰 문장을 바꿔줘."),
                    HumanMessage(content="문장: {content}\n감정: {emotion}\n유형: {post_type}")
                ]).format(content=content, emotion=emotion, post_type=post_type).to_string()
        
            def _mistral_template(self, content, emotion, post_type):
                template = "[INST] 문장: {content}\n감정: {emotion}\n유형: {post_type} [/INST]"
                return PromptTemplate.from_template(template).format(content=content, emotion=emotion, post_type=post_type)
        
            def _kanana_template(self, content, emotion, post_type):
                template = (
                    "### User:\n문장: {content}\n감정: {emotion}\n유형: {post_type}\n"
                    "### Assistant:"
                )
                return PromptTemplate.from_template(template).format(content=content, emotion=emotion, post_type=post_type)
        
            def _clovax_template(self, content, emotion, post_type):
                template = (
                    "### Instruction:\n다음 문장을 감정과 유형에 맞게 말투를 바꿔주세요.\n\n"
                    "### Input:\n문장: {content}\n감정: {emotion}\n유형: {post_type}\n\n"
                    "### Response:"
                )
                return PromptTemplate.from_template(template).format(content=content, emotion=emotion, post_type=post_type)
        ```

    - 사용 코드

        ```python
        router = PromptRouter(key)  # 모델에 맞는 프롬프트 선택
        prompt = router.get_prompt(content, emotion, post_type)  # 프롬프트 생성
        
        # 템플릿 확인
        print(prompt.format(content="오늘 뭐 먹지?", emotion="happy", post_type="cat"))
        ```

    - 후처리 코드

        ```python
        model_name = key.lower()
        
        if "clovax" in model_name:
            result = decoded.split("### Response:")[-1].strip()
        elif "mistral" in model_name:
            result = decoded.split("[/INST]")[-1].strip()
        elif "kanana" in model_name:
            result = decoded.split("### Assistant:")[-1].strip()
        elif "qwen" in model_name:
            if "<|im_start|>assistant" in decoded:
                result = decoded.split("<|im_start|>assistant")[-1].strip()
            else:
                result = decoded.strip()
        else:
            result = decoded.strip()
        
        result = result.split("\n")[0].strip()
        return result
        ```

- **출력 기대 형식**:
    - 여섯 가지 감정(emotion)과 두 가지 동물 유형(post_type)에 따라 맞춤 말투 적용

---

## 4. 파인튜닝 방식

- 업로드된 파인튜닝 모델 요약 (총 7종)

    | Model ID | Base Model | Method | DType | Dataset | Epoch |
    | --- | --- | --- | --- | --- | --- |
    | haebo/Meow-HyperCLOVAX-1.5B_FullFT_fp32_0527 | HyperCLOVAX-SEED-1.5B | FullFT | fp32 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-HyperCLOVAX-1.5B_LoRA_fp16_0527 | HyperCLOVAX-SEED-1.5B | LoRA | fp16 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-HyperCLOVAX-1.5B_QLoRA_nf4_0527 | HyperCLOVAX-SEED-1.5B | QLoRA | nf4 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-Qwen2.5-7B_QLoRA_nf4_0527 | Qwen2.5-7B-Instruct | QLoRA | nf4 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-kanana1.5-2.1B_QLoRA_nf4_0527 | Kanana 2.1B Instruct | QLoRA | nf4 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-kanana1.5-2.1B_LoRA_fp16_0527 | Kanana 2.1B Instruct | LoRA | fp16 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-kanana1.5-2.1B_FullFT_fp32_0527 | Kanana 2.1B Instruct | FullFT | fp32 | dataset_0527_made.jsonl | 3 |
    | haebo/Meow-Mistral-7B_QLoRA_nf4_0527 | Mistral-7B-v0.3 | QLoRA | nf4 | dataset_0527_made.jsonl | 3 |

> 📌 모든 모델은 동일한 dataset_0527_made.jsonl 데이터셋을 기반으로 3 epochs로 파인튜닝되었습니다.

- **사용 라이브러리**:
    - `transformers`, `peft`, `bitsandbytes`, `datasets`

- **학습 환경 (colab)**
    - GPU: NVIDIA A100 40GB / T4 16GB 등
    - CUDA: 12.4

- **추론 환경 (colab)**
    - GPU: NVIDIA T4 16GB
    - CUDA: 12.4

---

## 5. 파인튜닝 모델 성능 비교

| **별칭** | **모델명** | **방식** | **model dtype** | **Inference dtype** | **Mixed precision** | **출력 형식 적절성** | **출력 길이** | **이모티콘 사용** | **말투 변경** | **추론 속도 (sec)** | **vRAM 사용량** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GEMINI** | Gemini-flash-2.0 | API LLM | 비공개 (likely mixed) | 비공개 (자동 최적화) | ☑️ (Auto) | ✅ 적절 | ✅ 적절 | ✅ 적절 | ✅ 적절 | 0.5~1.5초 | - |
| **CLOVAX_1** ✅ | haebo/Meow-HyperCLOVAX-1.5B_FullFT_fp32_0527 | FullFT | fp32 | fp32 |  | ✅ 적절 | ❌ 과다 | ✅ 적절 | ✅ 적절 | 6~7초 | 6352MiB |
| **CLOVAX_1_1** | haebo/Meow-HyperCLOVAX-1.5B_FullFT_fp32_0527 | FullFT | fp32 | fp16 | ☑️ | ✅ 적절 | ❌ 과다 | ❌ 과다 | ✅ 적절 | 5~6초 | 3220MiB |
| **CLOVAX_2** | haebo/Meow-HyperCLOVAX-1.5B_LoRA_fp16_0527 | LoRA | fp16 | fp16 |  | ✅ 적절 | ✅ 적절 | ❌ 부족 | ❌ 부족 | 1~7초 | 3624MiB |
| **CLOVAX_3** | haebo/Meow-HyperCLOVAX-1.5B_QLoRA_nf4_0527 | QLoRA | nf4 | fp16 | ☑️ | ✅ 적절 | ✅ 적절 | ✅ 적절 | ❌ 부족 | 1~3초 | 3536MiB  |
| **Qwen_1** | haebo/Meow-Qwen2.5-7B_LoRA_8bit_0527 | QLoRA | 8bit | 8bit |  | ❌ 부적절 | ❌ 부족 | ❌ 부족 | ❌ 부족 | 36-37초 | 9140MiB |
| **Qwen_2** | haebo/Meow-Qwen2.5-7B_QLoRA_nf4_0527 | QLoRA | nf4 | fp16 | ☑️ | ❌ 부적절 | ❌ 부족 | ❌ 부족 | ❌ 부족 | 15~16초 | 7148MiB |
| **Kanana_1** | haebo/Meow-kanana1.5-2.1B_QLoRA_nf4_0527 | QLoRA | nf4 | fp16 | ☑️ | ✅ 적절 | ✅ 적절 | ❌ 부족 | ❌ 부족 | 15~16초 | 2562MiB |
| **Kanana_2** | haebo/Meow-kanana1.5-2.1B_LoRA_fp16_0527 | LoRA | fp16 | fp16 |  | ❌ 부적절 | ❌ 과다 | ❌ 부족 | ❌ 부족 | 9~10초 | 4708MiB |
| **Kanana_3** | haebo/Meow-kanana1.5-2.1B_FullFT_fp32_0527 | FullFT | fp32 | fp32 |  | ✅ 적절 | ❌ 과다 | ✅ 적절 | ❌ 부족 | 8-9초 | 8524MiB |
| **Mistral_1** | haebo/Meow-Mistral-7B_QLoRA_nf4_0527 | QLoRA | nf4 | fp16 | ☑️ | ✅ 적절 | ✅ 적절 | ❌ 부족 | ❌ 부족 | 7~16초 | 7152MiB |

- **출력 형식 적절성**: 프론프트와의 일관성 유지 유무
- **이상한 문장 포함**: 무관한 출력, 문법 오류 등
- 출력 형식 적절성 / 말투 변경 : ❌ 부적절 / ✅ 적절
- **이모티콘 사용 / 출력 길이**: ❌ 부족 / ❌ 과다 / ✅ 적절
- **추론 속도**: 입력당 평균 응답 시간 범위 (단일 사항 기준)
- **vRAM 사용량**: `torch.cuda.max_memory_allocated()` 기준


## 종합 분석

- **성능 vs 리소스 트레이드오프**:
    - QLoRA는 추론 속도와 vRAM 차이점에서 효율적이나 일부 출력 품질 이수 발생
    - Full fine-tuning은 출력 품질이 가장 우수하나 리소스 소모 큰 편
- **실제 적용**:
    - 제한된 리소스에서는 LoRA / QLoRA 방식이 적합
    - 품질 최우선일 경우 Full fine-tuning 결과 선택 가능
- **최종 선택:**
    - HyperCLOVAX-SEED-1.5B 모델을 기반으로 파인튜닝된 모델의 성능이 가장 좋았음.
    - 해당 모델을 중점적으로 분석하여 추가적인 성능 개선을 시도할 예정.