import json
import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open('knowledge.json', encoding='utf-8') as f:
    docs = json.load(f)

vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
index = vec.fit_transform([d['text'] for d in docs])
print('Документов:', len(docs), 'форма:', index.shape)

THRESHOLD = 0.15

def retrieve(question, k=2):
    scores = cosine_similarity(vec.transform([question]), index)[0]
    order = scores.argsort()[::-1][:k]
    return [(docs[i], float(scores[i])) for i in order]

def answer(question):
    hits = retrieve(question)
    if not hits or hits[0][1] < THRESHOLD:
        return 'Нет данных в базе знаний'
    doc, score = hits[0]
    return f"[{doc['id']}] {doc['text']} (score={score:.2f})"

print('\n--- ЗАДАНИЕ 1. Новый документ ---')
for q in ['Как забронировать игровое место?',
          'Как вернуть билет?', 'квазипиксель',
          'Когда нужна регистрация для турнира?']:
    print(q, '->', answer(q))

print('\n--- ЗАДАНИЕ 2. Таблица проверки (порог =', THRESHOLD, ') ---')
print(f"{'№':<3} {'Вопрос':<45} {'Ожидаемый':<10} {'Реальный':<10} {'Score':<8}")
print('-' * 80)

test_questions = [
    ('Как забронировать игровое место?', 'K1'),
    ('Какой размер призового фонда?',     'K5'),
    ('Где проходит турнир?',              'K3'),
    ('За сколько нужно записаться?',      'K7'),   # перефразированный
    ('Как испечь шарлотку?',              'Отказ'), # посторонний
]

for i, (q, expected) in enumerate(test_questions, 1):
    hits = retrieve(q)
    top_score = hits[0][1] if hits else 0.0
    if top_score < THRESHOLD:
        real = 'Отказ'
    else:
        real = hits[0][0]['id']
    print(f"{i:<3} {q:<45} {expected:<10} {real:<10} {top_score:<8.4f}")


print('\n--- ЗАДАНИЕ 3. Сравнение порогов ---')
thresholds = [0.05, 0.15, 0.40]
challenge_q = 'Нужна ли регистрация за 24 часа для онлайн-вебинара?'

for t in thresholds:
    THRESHOLD = t
    print(f"\n[ Порог = {t} ]")
    accepted = 0
    for q, _ in test_questions:
        res = answer(q)
        if res != 'Нет данных в базе знаний':
            accepted += 1
        print(f"  {q:<45} -> {res}")
        
# Мини-челлендж
    ch_res = answer(challenge_q)
    if ch_res != 'Нет данных в базе знаний':
        accepted += 1
    print(f"  [ЧЕЛЛ] {challenge_q:<45} -> {ch_res}")
    print(f"  Принято ответов: {accepted} из {len(test_questions) + 1}")
THRESHOLD = 0.15 

def make_prompt(question):
    hits = retrieve(question)
    if not hits or hits[0][1] < THRESHOLD:
        return None
    context = '\n'.join(f"[{d['id']}] {d['text']}" for d, s in hits if s >= THRESHOLD)
    return ('Ответь только по контексту, укажи id источника. '
            'Если ответа нет, скажи об этом.\nКонтекст:\n' +
            context + '\nВопрос: ' + question)

prompt = make_prompt('Как вернуть билет?')
print('\nКонтекст для LLM:', prompt)

if prompt and os.getenv('REAL_LLM') == '1':
    try:
        response = requests.post('http://127.0.0.1:11434/api/chat',
            json={'model': os.getenv('OLLAMA_MODEL', 'qwen2.5:0.5b'),
                  'messages': [{'role': 'user', 'content': prompt}],
                  'stream': False}, timeout=90)
        response.raise_for_status()
        print('LLM:', response.json()['message']['content'])
    except (requests.RequestException, KeyError, ValueError):
        print('LLM недоступна; используйте извлечённый текст')