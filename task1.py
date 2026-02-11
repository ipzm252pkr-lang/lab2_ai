"""
Оберіть довгий опис фільму з датасету netflix_titles.csv. Сформулюйте 5 запитань, відповіді на які точно присутні у тексті
"""

import json

long_text = """
Hush is a 2016 American slasher film directed and edited by Mike Flanagan, and starring Kate Siegel. The movie centers around Maddie Young, a deaf and mute writer who lives alone in a secluded house in the woods. Maddie lost her hearing and speech due to bacterial meningitis at the age of 13. She communicates through American Sign Language and lives a solitary life in a remote forest house. Her days are filled with writing, and her evenings are spent video-chatting with her sister Max and her friend Sarah, who is also her neighbor. Maddie is an accomplished author working on her latest novel titled Midnight Mass, which plays with multiple endings. The film was jointly produced by Trevor Macy through Intrepid Pictures and Jason Blum through Blumhouse Productions. It had its world premiere at South by Southwest on March 12, 2016, and was released by Netflix on April 8, 2016. One evening, Sarah visits Maddie to return a copy of one of her books. After Sarah leaves, the peace is abruptly shattered when a masked assailant murders Sarah outside Maddie's house. Maddie, unable to hear the commotion outside, continues her evening unaware of the danger lurking right outside her door. The killer soon realizes that Maddie is deaf and decides to terrorize her. He removes his mask, revealing an ordinary face, and begins a deadly cat-and-mouse game. Maddie tries several strategies to escape or outsmart the killer, including setting off her car alarm to attract attention, creating barricades, and attempting to shoot the killer with a crossbow she keeps for self-defense. In one of the most pivotal scenes, Maddie writes on the door of her house using her own blood the words "do it, coward" in a final act of defiance. The killer begins bashing the door with a crowbar while Maddie types up a description of the man and a message to her family on her laptop. She then locks herself in her bathroom armed with a knife. The killer crashes through the bathroom skylight and Maddie stabs him in the knee. She follows into the kitchen where she blasts his face with insecticide and uses her visual smoke alarm to disorient him. In the climax, Maddie uses her heightened senses of sight and touch to turn the tables on her assailant and ultimately defeats him. The film received positive reviews from critics, with an approval rating of 91% on Rotten Tomatoes. Director William Friedkin called it a great horror film, and it has been praised for Kate Siegel's performance and Mike Flanagan's atmospheric direction.
"""

questions_and_answers = [
    {
        "question": "У якому віці Медді втратила слух?",
        "answer": "13"
    },
    {
        "question": "Як називається роман, над яким працює Медді?",
        "answer": "Midnight Mass"
    },
    {
        "question": "Де відбулася світова прем'єра фільму?",
        "answer": "South by Southwest"
    },
    {
        "question": "Що Медді написала на дверях своєю кров'ю?",
        "answer": "do it, coward"
    },
    {
        "question": "Яким предметом вбивця почав ламати двері?",
        "answer": "crowbar"
    }
]


text_length = len(long_text.strip())
print(f"\nДовжина тексту: {text_length} символів")

if len(questions_and_answers) != 5:
    print(f"Помилка: потрібно 5 запитань, наявно {len(questions_and_answers)}")
    exit(1)

print("Кількість запитань: 5")
print("\nПеревірка відповідей у тексті:")

all_valid = True
for i, qa in enumerate(questions_and_answers, 1):
    answer_found = qa['answer'].lower() in long_text.lower()
    status = "✓" if answer_found else "✗"
    print(f"{status} Питання {i}: {qa['question']}")
    if not answer_found:
        all_valid = False

if not all_valid:
    print("\nПомилка: деякі відповіді не знайдено в тексті")
    exit(1)

print("\nТекст для аналізу:")
print(long_text)

print("\nКонтрольні запитання:")
for i, qa in enumerate(questions_and_answers, 1):
    print(f"{i}. {qa['question']}")
    print(f"   Відповідь: {qa['answer']}")

data = {
    "long_text": long_text,
    "questions_and_answers": questions_and_answers
}

with open('data.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print("Дані збережено у файл data.json")