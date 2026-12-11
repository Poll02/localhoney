"""Downloads the public password lists (with counts) used by the premise test.

Source: SecLists, Passwords/Leaked-Databases. Each file has one line per
distinct password in the form '<count> <password>'.
"""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/danielmiessler/SecLists/master/Passwords/Leaked-Databases/"
FILES = {
    "phpbb": "phpbb-withcount.txt",            # programming forum, ~255k accounts
    "myspace": "myspace-withcount.txt",        # social network (phishing), ~41k
    "singles": "singles.org-withcount.txt",    # Christian dating site, ~16k
    "faithwriters": "faithwriters-withcount.txt",  # Christian writers, ~10k
}

os.makedirs("data", exist_ok=True)  # run from the repository root
for name, fname in FILES.items():
    dst = os.path.join("data", fname)
    if os.path.exists(dst):
        print(f"{name}: already there")
        continue
    print(f"{name}: downloading {fname}")
    urllib.request.urlretrieve(BASE + fname, dst)
print("done")
