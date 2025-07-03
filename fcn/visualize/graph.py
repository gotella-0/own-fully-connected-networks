"""Отрисовка схемы нейросети с подписанными весами связей.

Matplotlib и networkx загружаются лениво, чтобы пакет оставался
импортируемым и без установленных опциональных библиотек.
"""


def draw_antifraud_net_with_weights_ru(filename="antifraud_scheme_weights.png"):
    """Рисует граф антифрод-сети.

    Входной слой (X): 4 фактора регистрации.
    Скрытый слой (H): сетевой и поведенческий сканеры.
    Выходной слой (Y): вердикт.

    Положительные веса - красным (штраф), отрицательные - синим (доверие).
    Толщина ребра зависит от абсолютного значения веса.
    """
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Для отрисовки схемы нужны библиотеки matplotlib и networkx."
        ) from exc

    G = nx.DiGraph()

    # Слои и подписи узлов
    nodes_x = {
        'x1': 'x1\nРиск IP',
        'x2': 'x2\nРиск Почты',
        'x3': 'x3\nСкорость',
        'x4': 'x4\nТелефон'
    }
    nodes_h = {
        'h1': 'h1\nСетевой Сканер',
        'h2': 'h2\nПовед. Сканер'
    }
    nodes_y = {
        'Y': 'Y\nВердикт'
    }

    pos = {}

    # x=0: Входной слой
    for i, (key, label) in enumerate(nodes_x.items()):
        G.add_node(label)
        pos[label] = (0, 3 - i * 1.6)  # Разнос по вертикали для 4 входов

    # x=2.5: Скрытый слой
    for i, (key, label) in enumerate(nodes_h.items()):
        G.add_node(label)
        pos[label] = (2.5, 1.5 - i * 2.5)  # Центрируем 2 нейрона

    # x=5: Выходной слой
    for i, (key, label) in enumerate(nodes_y.items()):
        G.add_node(label)
        pos[label] = (5, 0.5)  # Один нейрон в центре

    edges_info = [
        # Связи к Сетевому сканеру (h1)
        (nodes_x['x1'], nodes_h['h1'], 3.5),
        (nodes_x['x2'], nodes_h['h1'], 4.0),
        (nodes_x['x3'], nodes_h['h1'], 1.0),
        (nodes_x['x4'], nodes_h['h1'], -1.0),
        # Связи к Поведенческому сканеру (h2)
        (nodes_x['x1'], nodes_h['h2'], 0.5),
        (nodes_x['x2'], nodes_h['h2'], 1.0),
        (nodes_x['x3'], nodes_h['h2'], 4.5),
        (nodes_x['x4'], nodes_h['h2'], -4.0),
        # Связи от скрытого слоя к Выходу (Y)
        (nodes_h['h1'], nodes_y['Y'], 0.6),
        (nodes_h['h2'], nodes_y['Y'], 0.8)
    ]

    for u, v, w in edges_info:
        color = 'red' if w > 0 else 'blue'
        width = abs(w) * 0.5 + 0.5  # Толщина зависит от модуля веса
        G.add_edge(u, v, color=color, weight=w, width=width)

    edge_labels_dict = {(u, v): f'{w:.1f}' for u, v, w in edges_info}

    plt.figure(figsize=(12, 7))
    plt.title("Схема Нейросети Антифрод")

    nx.draw_networkx_nodes(G, pos, node_size=3200, node_color='lightgray',
                           edgecolors='black')
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold',
                            font_family='sans-serif')

    edge_colors = [G[u][v]['color'] for u, v in G.edges()]
    edge_widths = [G[u][v]['width'] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, edgelist=G.edges(), edge_color=edge_colors,
                           width=edge_widths, arrowsize=25, node_size=3200)

    # Подписи со значениями весов прямо на стрелках
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_dict,
                                 font_color='black', font_size=9,
                                 font_weight='bold', label_pos=0.3)

    # Легенда (пояснение цветов)
    plt.plot([], [], color='red', label='Положительный вес (Штраф)')
    plt.plot([], [], color='blue', label='Отрицательный вес (Доверие)')
    plt.legend(loc='lower left', bbox_to_anchor=(0.0, -0.1), fontsize=10,
               frameon=True)

    plt.axis('off')
    plt.tight_layout()

    plt.savefig(filename, dpi=100, bbox_inches='tight')
    print(f"Схема сети сохранена в файл '{filename}'")
    plt.show()