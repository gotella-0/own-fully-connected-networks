"""Интерактивная демонстрация антифрод-сети из части 1.

После ввода параметров регистрации выводит вердикт системы и сохраняет
схему сети с подписанными весами в PNG-файл.
"""

from fcn.manual.antifraud import forward


def main():
    print("=" * 60)
    print("Антифрод-система регистрации аккаунтов")
    print("=" * 60)

    print("Введите параметры новой регистрации (от 0.0 до 1.0):")

    x1 = float(input("1. Репутация IP (0.0 - чистый домашний, 1.0 - VPN/Proxy/Tor): "))
    x2 = float(input("2. Риск домена почты (0.0 - надежный, 1.0 - временная почта): "))
    x3 = float(input("3. Скорость заполнения (0.0 - медленно/человек, 1.0 - моментально/бот): "))
    x4 = float(input("4. Подтвержденный телефон (0.0 - нет, 1.0 - есть): "))

    h_raw, h, y_raw, y = forward((x1, x2, x3, x4))

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ ПРОВЕРКИ НА ФРОД:")
    print("=" * 60)

    print("\nПромежуточные оценки анализаторов:")
    for i, (raw, decision) in enumerate(zip(h_raw, h)):
        status = "ПОДОЗРЕНИЕ" if decision == 1 else "ЧИСТО"
        name = "Сетевой сканер" if i == 0 else "Поведенческий сканер"
        print(f"{name}: raw_score={raw:.2f}, триггер={status}")

    print(f"\nВзвешенная оценка системы: {y_raw:.2f}")
    if y == 1:
        print("ФИНАЛЬНОЕ РЕШЕНИЕ: БЛОКИРОВКА! Обнаружена подозрительная активность.")
    else:
        print("ФИНАЛЬНОЕ РЕШЕНИЕ: ПРОПУСТИТЬ. Регистрация одобрена.")

    draw_scheme()


def draw_scheme():
    """Сохранение схемы сети (не требует ввода данных)."""
    try:
        import matplotlib
        import networkx
    except ImportError:
        print("Ошибка: Не установлены необходимые библиотеки для рисования.")
        print("Установите: pip install matplotlib networkx")
        return

    from fcn.visualize.graph import draw_antifraud_net_with_weights_ru
    draw_antifraud_net_with_weights_ru()


if __name__ == "__main__":
    main()