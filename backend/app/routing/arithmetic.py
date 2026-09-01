import ast
import re
from typing import Optional, Union

# Common natural language math query prefixes
_PREFIX_PATTERNS = [
    r"^(?:can\s+you\s+|please\s+)?(?:calculate|compute|evaluate|solve)\s+",
    r"^(?:can\s+you\s+|please\s+)?(?:tell\s+me\s+)?(?:what\s+is|what's|whats|how\s+much\s+is)\s+",
]
_PREFIX_REGEX = re.compile("|".join(_PREFIX_PATTERNS), re.IGNORECASE)

# Trailing punctuation to strip
_TRAILING_PUNCT_REGEX = re.compile(r"[\?\.\!\;\,\s]+$")

# Strict character whitelist for arithmetic expressions:
# Only allow digits, whitespace, decimal point, parentheses, and math operators
_ALLOWED_CHARS_REGEX = re.compile(r"^[0-9\s\+\-\*\/\%\^\.\(\)\×xX]+$")

# Operator presence check
_OPERATOR_REGEX = re.compile(r"[\+\-\*\/\%\^]|(?<=\d)\s*[xX×]\s*(?=\d)")

# Exponent safety limit to avoid CPU lockup / DoS
_MAX_POWER_EXPONENT = 10000
_MAX_POWER_BASE = 1000000


def clean_arithmetic_query(query: str) -> Optional[str]:
    """
    Strips natural language wrappers and checks if query matches safe arithmetic character patterns.
    Returns cleaned expression candidate or None.
    """
    if not query or not isinstance(query, str):
        return None

    cleaned = query.strip()
    # Strip natural language prefixes
    cleaned = _PREFIX_REGEX.sub("", cleaned).strip()
    # Strip trailing punctuation
    cleaned = _TRAILING_PUNCT_REGEX.sub("", cleaned).strip()

    if not cleaned:
        return None

    # Normalize verbal power phrasing e.g. "10 power 2", "10 raised to the power of 5"
    cleaned = re.sub(
        r"(?<=\d)\s*(?:raised\s+to\s+the\s+power\s+of|to\s+the\s+power\s+of|raised\s+to\s+the\s+power|to\s+the\s+power|power\s+of|power)\s*(?=\d)",
        " ** ",
        cleaned,
        flags=re.IGNORECASE
    )

    # Check if character set strictly contains only numbers and math symbols
    if not _ALLOWED_CHARS_REGEX.match(cleaned):
        return None

    # Must contain at least one digit
    if not any(c.isdigit() for c in cleaned):
        return None

    # Must contain at least one operator (to avoid treating bare numbers like "2024" as arithmetic)
    if not _OPERATOR_REGEX.search(cleaned):
        return None

    # Normalize unicode multiplication '×' and flanked 'x'/'X' to '*'
    cleaned = cleaned.replace("×", "*")
    cleaned = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", cleaned)

    # Normalize '^' to '**' for exponentiation
    cleaned = cleaned.replace("^", "**")

    return cleaned


def _eval_ast_node(node: ast.AST) -> Union[int, float]:
    """
    Recursively and safely evaluates an AST node with strict whitelist.
    """
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    elif isinstance(node, ast.Constant):
        # In Python 3.8+, numbers are ast.Constant. Ensure value is int or float (NOT bool or str).
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed constant type: {type(node.value)}")
        return node.value

    elif isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        elif isinstance(node.op, ast.USub):
            return -operand
        else:
            raise ValueError(f"Disallowed unary operator: {type(node.op)}")

    elif isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)

        if isinstance(node.op, ast.Add):
            return left + right
        elif isinstance(node.op, ast.Sub):
            return left - right
        elif isinstance(node.op, ast.Mult):
            return left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero")
            return left / right
        elif isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("Division by zero")
            return left // right
        elif isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("Modulo by zero")
            return left % right
        elif isinstance(node.op, ast.Pow):
            # Guard against huge power calculations
            if abs(right) > _MAX_POWER_EXPONENT or (abs(left) > _MAX_POWER_BASE and right > 100):
                raise ValueError("Exponent or base too large")
            return left ** right
        else:
            raise ValueError(f"Disallowed binary operator: {type(node.op)}")

    else:
        raise ValueError(f"Disallowed AST node: {type(node)}")


def evaluate_arithmetic(query: str) -> Optional[Union[int, float]]:
    """
    Deterministically evaluates an arithmetic expression safely using AST parsing.
    Returns numeric result (int or float) if query is a valid arithmetic expression, else None.
    Never executes arbitrary code or raises uncaught parsing/evaluation exceptions.
    """
    candidate = clean_arithmetic_query(query)
    if not candidate:
        return None

    try:
        # Parse into AST in 'eval' mode
        tree = ast.parse(candidate, mode="eval")
        result = _eval_ast_node(tree)
        return result
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None


def is_arithmetic(query: str) -> bool:
    """
    Checks if a query is a valid deterministic arithmetic expression.
    """
    return evaluate_arithmetic(query) is not None


def format_arithmetic_result(value: Union[int, float]) -> str:
    """
    Formats the arithmetic calculation result cleanly into a string.
    e.g. 4.0 -> "4", 180.0 -> "180", 25.0 -> "25", 3.14 -> "3.14"
    """
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        # Format floating-point numbers without excessive decimal noise
        formatted = f"{value:.10f}".rstrip("0").rstrip(".")
        return formatted
    return str(value)
