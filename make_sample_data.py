"""Generate a small SYNTHETIC demo dataset (data/sample_sms.csv).

This exists only so the project runs out of the box. For real results use the
UCI SMS Spam Collection (see data/download_uci.py).
"""
import csv
import random

random.seed(7)

PRIZES = ["iPhone", "holiday trip", "gift voucher", "cash prize", "laptop", "mobile recharge"]
SPAM_TEMPLATES = [
    "Congratulations! You won a free {p}. Call {n} now to claim your reward",
    "WINNER! You have been selected for a {p}. Reply YES to claim today",
    "URGENT: your account has been suspended. Click http://verify-{n}.example now",
    "Free entry! Text WIN to {n} to receive a {p}. Limited time offer",
    "Get a cash loan up to {a} approved instantly. Reply now, no documents needed",
    "Exclusive deal: {a}% off everything, buy now, offer ends tonight",
    "Final notice: claim your {p} before midnight, call {n} immediately",
]
SUBJECTS = ["maths", "physics", "DSA", "python", "chemistry", "electronics", "english", "AI"]
WHEN = ["today", "tomorrow", "tonight", "on Monday", "after class", "this weekend",
        "before lunch", "on Friday"]
HAM_TEMPLATES = [
    "Are we still meeting for lunch {w}?",
    "I will reach college by {a} am, wait for me near the gate",
    "Can you send me the {s} notes from class?",
    "Don't forget the {s} assignment is due {w}",
    "Thanks for helping me with the project, really appreciate it",
    "Mom said dinner is ready, come home soon",
    "The {s} lecture got cancelled, see you in the library {w}",
    "Let's study {s} together {w}, I am free after four",
    "Happy birthday! Hope you have a great day with your family",
    "Did you finish the {s} lab report? Please share it with me",
]


def fill(template):
    return template.format(
        p=random.choice(PRIZES), n=random.randint(10000, 99999),
        a=random.choice([5, 10, 20, 50, 5000, 20000]),
        s=random.choice(SUBJECTS), w=random.choice(WHEN))


def build(label, templates, count):
    rows = set()
    for _ in range(count * 50):  # bounded, so it can never loop forever
        if len(rows) >= count:
            break
        rows.add(fill(random.choice(templates)))
    return [(label, text) for text in sorted(rows)]


if __name__ == "__main__":
    rows = build("spam", SPAM_TEMPLATES, 150) + build("ham", HAM_TEMPLATES, 150)
    random.shuffle(rows)
    with open("data/sample_sms.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to data/sample_sms.csv")
