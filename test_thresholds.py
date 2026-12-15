import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Загрузка данных
with open('knowledge.json', encoding='utf-8') as f:
    docs = json.load(f)

vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
index = vec.fit_transform([d['text'] for d in docs])

def retrieve(question, k=2):
    scores = cosine_similarity(vec.transform([question]), index)[0]
    order = scores.argsort()[::-1][:k]
    return [(docs[i], float(scores[i])) for i in order]

def answer(question, threshold):
    hits = retrieve(question)
    if not hits or hits[0][1] < threshold:
        return f"Отказ (score={hits[0][1]:.4f})"
    doc, score = hits[0]
    return f"{doc['id']} (score={score:.4f})"

# Тестовые вопросы
questions = [
    'Как забронировать игровое место?',
    'Какой размер призового фонда?',
    'Где проходит турнир?',
    'За сколько времени до начала нужно записаться?',
    'Какой рецепт шарлотки?'
]

thresholds = [0.05, 0.15, 0.40]

print("=" * 80)
print("СРАВНЕНИЕ ПОРОГОВ")
print("=" * 80)

for threshold in thresholds:
    print(f"\n--- Порог: {threshold} ---")
    accepted = 0
    for q in questions:
        result = answer(q, threshold)
        print(f"{q[:40]:40} -> {result}")
        if not result.startswith("Отказ"):
            accepted += 1
    print(f"Принятых ответов: {accepted} из {len(questions)}")