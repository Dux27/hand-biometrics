import json
import sqlite3
import time

import cv2
import numpy as np

from hand_identification.segmentation.geometry import SKELETON_FEATURES, GeometryAnalyzer, draw, palm_length

DATABASE = "hands.db"
# Typical spread of each feature (19 skeleton, 11 contour) between photos of the
# same person with a good pose, measured on the 11k Hands dataset.
FEATURE_SPREAD = np.array([
    0.0109, 0.0152, 0.0213, 0.0279, 0.0063, 0.0145, 0.0209, 0.0267, 0.0132, 0.0200,
    0.0258, 0.0044, 0.0133, 0.0197, 0.0250, 0.0091, 0.0164, 0.0207, 0.0243,
    0.0282, 0.0129, 0.0076, 0.0125, 0.0081, 0.0159, 0.0124, 0.0111, 0.0096, 0.0574, 0.0128,
])
FEATURE_COUNT = len(FEATURE_SPREAD)
THRESHOLD = 1.5        # equal false accept / false reject rate on 11k Hands, good pose, 3 photos (1.54)
AMBIGUOUS_GAP = 0.15   # identification: two best scores closer than this = ambiguous
REGISTRATION_SAMPLES = 30
SCAN_SAMPLES = 5
POSE_HINTS = {
    "straight": "Wyprostuj palce.",
    "spread": "Rozsuń palce.",
    "tilt": "Ustaw dłoń płasko, przodem do kamery.",
    "size": "Przybliż dłoń do kamery.",
    "margin": "Cała dłoń musi być w kadrze.",
}

def check_frame(geometry):
    """(30 proporcji dłoni albo None, wskazówki dla użytkownika).
    Klatka jest używana tylko przy dobrze ułożonej dłoni."""
    if geometry is None:
        return None, ["Nie widać dłoni."]
    hints = [POSE_HINTS[problem] for problem in geometry.pose_problems()]
    features = geometry.features
    measured = (palm_length(geometry.landmarks) >= 20 and np.isfinite(features).all()
                and not np.any(features > 5) and not np.any(features[SKELETON_FEATURES:] == 0))
    if not measured and not hints:
        hints = ["Nie udało się zmierzyć dłoni. Popraw ułożenie."]
    return (features if not hints else None), hints

def ascii_text(text):
    """cv2.putText zna tylko ASCII."""
    return text.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))

def is_current(mean):
    """Wzorce zapisane starszą wersją programu mają inną liczbę cech."""
    return len(mean) == FEATURE_COUNT

def capture(count):
    """Zbierz pomiary z kamery. Pobieranie zaczyna się dopiero po naciśnięciu spacji."""
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Nie można otworzyć kamery.")

    analyzer = GeometryAnalyzer(rotations=False)
    measurements = []
    started = False
    print(" Ułóż dłoń tak, żeby była cała widoczna na podglądzie, i naciśnij SPACJĘ.")
    print(" Q anuluje.")
    try:
        while len(measurements) < count:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Nie udało się odczytać obrazu z kamery.")

            geometry = analyzer(frame)
            features, hints = check_frame(geometry)
            if geometry is not None:
                frame = draw(frame, geometry)

            label = f"Ujecia: {len(measurements)}/{count}" if started else "SPACJA: zacznij"
            lines = [label, *(hints or ["Dlon ulozona dobrze."])]
            for row, line in enumerate(lines):
                color = (0, 255, 0) if row == 0 or not hints else (0, 165, 255)
                cv2.putText(frame, ascii_text(line), (10, 30 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Biometria dloni - Q: anuluj", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise RuntimeError("Skanowanie anulowane.")
            if key == ord(" "):
                started = True

            if started and features is not None:
                measurements.append(features)
                print(f" {len(measurements)}/{count}: OK")
                if len(measurements) < count:
                    time.sleep(0.5)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return np.array(measurements)

def create_table(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            name TEXT PRIMARY KEY,
            mean TEXT NOT NULL,
            std TEXT NOT NULL
        )
    """)

def save_template(name, mean, std):
    """Zapisz wzorzec użytkownika, bez przechowywania zdjęć."""
    with sqlite3.connect(DATABASE) as db:
        create_table(db)
        db.execute(
            "INSERT INTO users VALUES (?, ?, ?)",
            (name, json.dumps(mean.tolist()), json.dumps(std.tolist())),
        )

def list_users():
    """Pobierz użytkowników i ich wzorce z bazy danych."""
    with sqlite3.connect(DATABASE) as db:
        create_table(db)
        rows = db.execute("SELECT name, mean, std FROM users ORDER BY name").fetchall()

    return [
        (name, np.array(json.loads(mean)), np.array(json.loads(std)))
        for name, mean, std in rows
    ]

def delete_user(name):
    """Usuń wzorzec użytkownika z bazy."""
    with sqlite3.connect(DATABASE) as db:
        create_table(db)
        cursor = db.execute("DELETE FROM users WHERE name = ?", (name,))
        return cursor.rowcount > 0

def manage_database():
    """Wyświetl zapisane osoby i pozwól usunąć wybraną."""
    while True:
        users = list_users()
        clear_screen()
        print(" === BAZA DANYCH ===")
        if not users:
            print(" Baza jest pusta.")
        else:
            for index, (name, mean, _) in enumerate(users, start=1):
                outdated = "" if is_current(mean) else " (stary wzorzec, zarejestruj ponownie)"
                print(f" {index}. {name}{outdated}")
        print(" \nU. Usuń osobę")
        print(" 3. Wstecz")
        choice = menu_choice({"u", "U", "3"})
        if choice == "3":
            return
        if not users:
            show_result("Nie ma osób do usunięcia.")
            continue

        number = menu_choice({str(i) for i in range(1, len(users) + 1)})
        name = users[int(number) - 1][0]
        confirm = input(f" Usunąć użytkownika {name}? (t/n): ").strip().lower()
        if confirm == "t":
            delete_user(name)
            show_result(f"Usunięto użytkownika: {name}")
        else:
            show_result("Anulowano usuwanie.")

def match_score(samples, mean):
    """Odległość mediany próbek od wzorca: średnia kwadratowa różnic w jednostkach
    typowego rozrzutu cech jednej osoby (pojedyncze skrajne różnice są ograniczone)."""
    difference = (np.median(samples, axis=0) - mean) / FEATURE_SPREAD
    return float(np.sqrt(np.mean(np.minimum(difference**2, 100))))

def identify(samples, users):
    """Ranking [(wynik, nazwa)] od najlepszego i status: match, ambiguous albo no_match."""
    scores = sorted((match_score(samples, mean), name) for name, mean, _ in users if is_current(mean))
    if not scores or scores[0][0] >= THRESHOLD:
        return scores, "no_match"
    if len(scores) > 1 and scores[1][0] - scores[0][0] < AMBIGUOUS_GAP:
        return scores, "ambiguous"
    return scores, "match"

def clear_screen():
    """Wyczyść konsolę (terminal ANSI)."""
    print("\033[2J\033[H", end="")

def menu_choice(allowed):
    while True:
        choice = input(" Wybór: ").strip()
        if choice in allowed:
            return choice
        print(" Nieprawidłowy wybór.")

def show_result(message):
    clear_screen()
    for line in message.splitlines():
        print(f" {line}")
    print(" \n3. Wstecz")
    menu_choice({"3"})

def registration():
    while True:
        clear_screen()
        print(" === REJESTRACJA ===")
        print(" - Pokaż całą dłoń od strony wewnętrznej.")
        print(" - Rozsuń lekko palce i utrzymuj podobną pozycję.")
        print(" - Po naciśnięciu spacji kamera pobierze 30 ujęć.")
        print(" \n1. Rozpocznij rejestrację")
        print(" 3. Wstecz")

        if menu_choice({"1", "3"}) == "3":
            return

        clear_screen()
        print(" === NAZWA UŻYTKOWNIKA ===")
        print(" 3. Wstecz")
        name = input(" Login / ID: ").strip()
        if name == "3":
            continue
        if not name:
            show_result("Login nie może być pusty.")
            continue
        if any(user[0] == name for user in list_users()):
            show_result("Taki login już istnieje w bazie.")
            continue

        clear_screen()
        try:
            samples = capture(REGISTRATION_SAMPLES)
            mean = samples.mean(axis=0)
            std = np.maximum(samples.std(axis=0), 0.05)
            save_template(name, mean, std)
            show_result(f"Zarejestrowano użytkownika: {name}")
        except (RuntimeError, sqlite3.IntegrityError) as error:
            show_result(f"Błąd rejestracji: {error}")
        return

def verification():
    users = list_users()
    clear_screen()
    if not users:
        show_result("Brak użytkowników. Najpierw wykonaj rejestrację.")
        return

    print(" === WERYFIKACJA ===")
    print(" Wybierz osobę, za którą się podajesz:")
    # Pomijamy numer 3, ponieważ oznacza on zawsze powrót.
    choices = {
        str(i if i < 3 else i + 1): user
        for i, user in enumerate(users, start=1)
    }
    for number, (name, _, _) in choices.items():
        print(f" {number}. {name}")
    print(" 3. Wstecz")

    choice = menu_choice(set(choices) | {"3"})
    if choice == "3":
        return

    name, mean, _ = choices[choice]
    if not is_current(mean):
        show_result(f"Wzorzec {name} jest ze starszej wersji programu. Zarejestruj tę osobę ponownie.")
        return
    clear_screen()
    try:
        samples = capture(SCAN_SAMPLES)
        score = match_score(samples, mean)
        status = "DOPASOWANO" if score < THRESHOLD else "BRAK ZGODNOŚCI"
        show_result(f"Weryfikacja: {name}\nWynik: {score:.2f} (próg {THRESHOLD})\n{status}")
    except RuntimeError as error:
        show_result(f"Błąd weryfikacji: {error}")

def identification():
    users = list_users()
    clear_screen()
    if not users:
        show_result("Brak użytkowników. Najpierw wykonaj rejestrację.")
        return

    print(" === IDENTYFIKACJA ===")
    print(" Program porówna Twoją dłoń ze wszystkimi zapisanymi osobami.")
    print(" \n1. Rozpocznij skanowanie")
    print(" 3. Wstecz")
    if menu_choice({"1", "3"}) == "3":
        return

    clear_screen()
    try:
        samples = capture(SCAN_SAMPLES)
        scores, status = identify(samples, users)
        if not scores:
            show_result("Wszystkie wzorce są ze starszej wersji programu. Zarejestruj osoby ponownie.")
            return
        ranking = "\n".join(f"{candidate}: {candidate_score:.2f}" for candidate_score, candidate in scores)
        if status == "no_match":
            result = "BRAK ZGODNOŚCI"
        elif status == "ambiguous":
            result = "NIEJEDNOZNACZNY WYNIK — ZESKANUJ PONOWNIE"
        else:
            result = f"Najbliższa osoba: {scores[0][1]}\nDOPASOWANO"
        show_result(f"{result}\nWyniki:\n{ranking}")
    except RuntimeError as error:
        show_result(f"Błąd identyfikacji: {error}")

def recognition():
    while True:
        clear_screen()
        print(" === ROZPOZNAWANIE ===")
        print(" 1. Weryfikacja (wskazujesz użytkownika)")
        print(" 2. Identyfikacja (najbliższy użytkownik)")
        print(" 3. Wstecz")

        match menu_choice({"1", "2", "3"}):
            case "1":
                verification()
            case "2":
                identification()
            case "3":
                return

def main():
    while True:
        clear_screen()
        print(" === BIOMETRIA DŁONI ===")
        print(" 1. Rejestracja")
        print(" 2. Rozpoznawanie")
        print(" 3. Baza danych")
        print(" 4. Wyjście")

        match menu_choice({"1", "2", "3", "4"}):
            case "1":
                registration()
            case "2":
                recognition()
            case "3":
                manage_database()
            case "4":
                clear_screen()
                return

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print(" \nWyjście.")
