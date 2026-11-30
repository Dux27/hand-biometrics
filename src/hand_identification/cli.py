import sqlite3
import time

import cv2
import numpy as np

from hand_identification import biometrics, config, database
from hand_identification.geometry import GeometryAnalyzer, draw

ASCII = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")  # cv2.putText has no Polish letters
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)


def say(*lines):
    for line in lines:
        print(f" {line}")


def clear_screen():
    print("\033[2J\033[H", end="")


def menu_choice(allowed):
    while True:
        choice = input(" Wybór: ").strip()
        if choice in allowed:
            return choice
        say("Nieprawidłowy wybór.")


def show_result(message):
    clear_screen()
    say(*message.splitlines(), "", "3. Wstecz")
    menu_choice({"3"})


def capture(count):
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Nie można otworzyć kamery.")

    analyzer = GeometryAnalyzer()
    samples = []
    started = False
    say("Ułóż dłoń tak, żeby była cała widoczna na podglądzie, i naciśnij SPACJĘ.", "Q anuluje.")
    try:
        while len(samples) < count:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Nie udało się odczytać obrazu z kamery.")

            geometry = analyzer(frame)
            features, hints = biometrics.check_frame(geometry)
            if geometry is not None:
                frame = draw(frame, geometry)

            lines = [f"Ujecia: {len(samples)}/{count}" if started else "SPACJA: zacznij"]
            lines += hints or ["Dłoń ułożona dobrze."]
            for row, line in enumerate(lines):
                color = ORANGE if row and hints else GREEN
                cv2.putText(frame, line.translate(ASCII), (10, 30 + 30 * row),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Biometria dloni - Q: anuluj", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise RuntimeError("Skanowanie anulowane.")
            started = started or key == ord(" ")

            if started and features is not None:
                samples.append(features)
                say(f"{len(samples)}/{count}: OK")
                if len(samples) < count:
                    time.sleep(config.CAPTURE_PAUSE)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return np.array(samples)


def registration():
    while True:
        clear_screen()
        say("=== REJESTRACJA ===",
            "- Pokaż całą dłoń od strony wewnętrznej.",
            "- Rozsuń lekko palce i utrzymuj podobną pozycję.",
            f"- Po naciśnięciu spacji kamera pobierze {config.REGISTRATION_SAMPLES} ujęć.",
            "", "1. Rozpocznij rejestrację", "3. Wstecz")
        if menu_choice({"1", "3"}) == "3":
            return

        clear_screen()
        say("=== NAZWA UŻYTKOWNIKA ===", "3. Wstecz")
        name = input(" Login / ID: ").strip()
        if name == "3":
            continue
        if not name:
            show_result("Login nie może być pusty.")
            continue
        if database.find_user(name):
            show_result("Taki login już istnieje w bazie.")
            continue

        clear_screen()
        try:
            database.add_user(name, capture(config.REGISTRATION_SAMPLES))
            show_result(f"Zarejestrowano użytkownika: {name}")
        except (RuntimeError, sqlite3.IntegrityError) as error:
            show_result(f"Błąd rejestracji: {error}")
        return


def verification():
    users = database.list_users()
    clear_screen()
    if not users:
        show_result("Brak użytkowników. Najpierw wykonaj rejestrację.")
        return

    say("=== WERYFIKACJA ===", "Wybierz osobę, za którą się podajesz:")
    # 3 always means "back", so the user numbers skip it.
    choices = {str(i if i < 3 else i + 1): user for i, user in enumerate(users, start=1)}
    for number, (name, _) in choices.items():
        say(f"{number}. {name}")
    say("3. Wstecz")
    choice = menu_choice(set(choices) | {"3"})
    if choice == "3":
        return

    name, template = choices[choice]
    if not biometrics.is_current(template):
        show_result(f"Wzorzec {name} jest ze starszej wersji programu. Zarejestruj tę osobę ponownie.")
        return
    clear_screen()
    try:
        score = biometrics.match_score(capture(config.SCAN_SAMPLES), template)
        status = "DOPASOWANO" if score < config.THRESHOLD else "BRAK ZGODNOŚCI"
        show_result(f"Weryfikacja: {name}\nWynik: {score:.2f} (próg {config.THRESHOLD})\n{status}")
    except RuntimeError as error:
        show_result(f"Błąd weryfikacji: {error}")


def identification():
    users = database.list_users()
    clear_screen()
    if not users:
        show_result("Brak użytkowników. Najpierw wykonaj rejestrację.")
        return

    say("=== IDENTYFIKACJA ===", "Program porówna Twoją dłoń ze wszystkimi zapisanymi osobami.",
        "", "1. Rozpocznij skanowanie", "3. Wstecz")
    if menu_choice({"1", "3"}) == "3":
        return

    clear_screen()
    try:
        scores, status = biometrics.identify(capture(config.SCAN_SAMPLES), users)
    except RuntimeError as error:
        show_result(f"Błąd identyfikacji: {error}")
        return
    if not scores:
        show_result("Wszystkie wzorce są ze starszej wersji programu. Zarejestruj osoby ponownie.")
        return

    headline = {
        "match": f"Najbliższa osoba: {scores[0][1]}\nDOPASOWANO",
        "ambiguous": "NIEJEDNOZNACZNY WYNIK — ZESKANUJ PONOWNIE",
        "no_match": "BRAK ZGODNOŚCI",
    }[status]
    ranking = "\n".join(f"{name}: {score:.2f}" for score, name in scores)
    show_result(f"{headline}\nWyniki:\n{ranking}")


def recognition():
    while True:
        clear_screen()
        say("=== ROZPOZNAWANIE ===", "1. Weryfikacja (wskazujesz użytkownika)",
            "2. Identyfikacja (najbliższy użytkownik)", "3. Wstecz")
        match menu_choice({"1", "2", "3"}):
            case "1":
                verification()
            case "2":
                identification()
            case "3":
                return


def manage_database():
    while True:
        users = database.list_users()
        clear_screen()
        say("=== BAZA DANYCH ===")
        if not users:
            say("Baza jest pusta.")
        for index, (name, template) in enumerate(users, start=1):
            outdated = "" if biometrics.is_current(template) else " (stary wzorzec, zarejestruj ponownie)"
            say(f"{index}. {name}{outdated}")
        say("", "U. Usuń osobę", "3. Wstecz")
        if menu_choice({"u", "U", "3"}) == "3":
            return
        if not users:
            show_result("Nie ma osób do usunięcia.")
            continue

        say("Numer osoby do usunięcia:")
        name = users[int(menu_choice({str(i) for i in range(1, len(users) + 1)})) - 1][0]
        if input(f" Usunąć użytkownika {name}? (t/n): ").strip().lower() == "t":
            database.delete_user(name)
            show_result(f"Usunięto użytkownika: {name}")
        else:
            show_result("Anulowano usuwanie.")


def main():
    try:
        while True:
            clear_screen()
            say("=== BIOMETRIA DŁONI ===", "1. Rejestracja", "2. Rozpoznawanie", "3. Baza danych", "4. Wyjście")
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
    except (KeyboardInterrupt, EOFError):
        say("", "Wyjście.")


if __name__ == "__main__":
    main()
