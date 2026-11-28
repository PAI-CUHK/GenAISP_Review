from __future__ import annotations

from prepare_figure_inputs import ensure_prepared, read_lines, get_info, FILES


def require_whitelisted_figure7_selections(selections):
    folder = ensure_prepared()
    allowed = set()
    for name in FILES:
        allowed.update(get_info(row)[0] for row in read_lines(folder / name))
    selected = {str(row['paper_id']) for row in selections}
    disallowed = sorted(selected - allowed)
    if disallowed:
        raise RuntimeError(
            'Figure 7 contains selected studies excluded by the authoritative '
            'generativity classification CSV: ' + ', '.join(disallowed) + '. '
            'Stop: review and reselect eligible evidence, and recompute pooled '
            'effects before plotting. Do not reuse a previous PNG/PDF.'
        )
    print(f'Figure 7 whitelist gate: PASS ({len(selected)} selected unique articles).')
