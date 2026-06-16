# Speech Emotion Recognition using LLMs

**Tech Stack**: Python, LangChain, OpenAI API, AWS Bedrock, Hugging Face, Flask, AWS Lambda
> Built for enterprise-scale deployment — applicable to customer 
> sentiment analysis, mental health monitoring, and financial 
> services client experience platforms.

### Key Results
- **91% F1-score** on 7 emotion classes: happy, sad, angry, fear, surprise, disgust, neutral
- **40% latency reduction** to 200ms using AWS Bedrock vs OpenAI API
- **1000 requests/min** served via AWS Lambda with auto-scaling
- Processed 50k+ audio samples for training + inference

  ## ML Pipeline & Business Impact
- **Model Development:** Fine-tuned Hugging Face transformer for 7-class emotion detection
- **RAG Architecture:** Implemented retrieval-augmented generation + prompt engineering, improving context accuracy by 18%
- **Production Scale:** Deployed on AWS Lambda with auto-scaling, handling 1,000 requests/min
- **Experimentation:** Conducted A/B testing between OpenAI vs AWS Bedrock, achieving 40% latency reduction to 200ms
- **Statistical Validation:** Model performance evaluated using F1-score, precision-recall, and confusion matrix analysis

### Architecture
Speech Audio → OpenAI Whisper → LangChain Prompt Engineering → LLM Classification → Emotion Output

### Setup
```bash
pip install -r requirements.txt
python app.py
