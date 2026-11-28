"""Deterministically check the pilot's integer linear equations without eval()."""
from fractions import Fraction
import re


def verify_equation(question, prediction):
    match = re.fullmatch(r'Solve (-?\d+)x ([+-]) (\d+) = (-?\d+)\.', question)
    if not match or not isinstance(prediction, dict) or prediction.get('route') != 'derive':
        return {'status': 'unsupported', 'method': 'integer_linear_equation'}
    a, sign, b, c = match.groups()
    a, b, c = int(a), int(b) * (1 if sign == '+' else -1), int(c)
    if a == 0:
        return {'status': 'unsupported', 'method': 'integer_linear_equation'}
    expected = Fraction(c-b, a)
    answer = prediction.get('answer', '')
    parsed = re.fullmatch(r'x\s*=\s*(-?\d+(?:/[1-9]\d*)?)', answer) if isinstance(answer, str) else None
    correct = bool(parsed) and Fraction(parsed.group(1)) == expected
    return {'status': 'correct' if correct else 'incorrect',
            'method': 'integer_linear_equation', 'verified_answer': f'x = {expected}',
            'scope': 'Final answer only; does not validate every generated solution step.'}
