"""Rules applied to decoded place strings, tested against the Kaggle labelling convention.

The teacher labels used for training and for half A / half B mark the country «Україна» (about 12% of
their places), but the 26 human-labelled Kaggle sample posts (gold26) never do. Dropping it raised gold26
F1 from 0.853 to 0.901, yet the public leaderboard score fell from 0.628 to 0.608 (notebook 07, step 4):
the hidden test labels do mark «Україна». Kept so the experiment can be reproduced; not used for
submissions.
"""

import re

COUNTRY = re.compile(r"^Україн", re.IGNORECASE)


def drop_country(places):
    """Remove every form of «Україна» (Україна, України, Україні, Україну, Україною)."""
    return [place for place in places if not COUNTRY.match(place.strip())]
