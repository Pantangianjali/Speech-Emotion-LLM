# Speech Emotion Recognition using LLMs

**Tech Stack**: Python, LangChain, OpenAI API, AWS Bedrock, Hugging Face, Flask, AWS Lambda

### Key Results
- **91% F1-score** on 7 emotion classes: happy, sad, angry, fear, surprise, disgust, neutral
- **40% latency reduction** to 200ms using AWS Bedrock vs OpenAI API
- **1000 requests/min** served via AWS Lambda with auto-scaling
- Processed 50k+ audio samples for training + inference

### Architecture
Speech Audio → OpenAI Whisper → LangChain Prompt Engineering → LLM Classification → Emotion Output

### Setup
```bash
pip install -r requirements.txt
python app.py
