"""Password datasets: reading lists with counts and disjoint splits by account."""
import re
import string

ALLOWED = set(string.ascii_letters + string.digits + string.punctuation)
COUNT_LINE = re.compile(r"^\s*(\d+) (.*)$")


def read_accounts(path, max_chars):
    """One entry per account (counts expanded), only passwords the model can represent."""
    accounts, kept, total = [], 0, 0
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            m = COUNT_LINE.match(line)
            count, pwd = (int(m.group(1)), m.group(2)) if m else (1, line)
            total += count
            if 1 <= len(pwd) <= max_chars and all(ch in ALLOWED for ch in pwd):
                accounts.extend([pwd] * count)
                kept += count
    return accounts, kept / max(total, 1)


def split_accounts(accounts, rng, n_train, n_test):
    acc = list(accounts)
    rng.shuffle(acc)
    n_test = min(n_test, len(acc) // 4)
    n_train = min(n_train, len(acc) - n_test)
    return acc[n_test:n_test + n_train], acc[:n_test]


def split_for_attack(accounts, rng, n_users, n_train):
    acc = list(accounts)
    rng.shuffle(acc)
    test = acc[:n_users]
    clf = acc[n_users:2 * n_users]
    rest = acc[2 * n_users:]
    half = min(n_train, len(rest) // 2)
    return dict(test=test, clf=clf, defender=rest[:half], attacker=rest[half:2 * half])


def valid(pw, max_chars):
    return 1 <= len(pw) <= max_chars and all(ch in ALLOWED for ch in pw)
