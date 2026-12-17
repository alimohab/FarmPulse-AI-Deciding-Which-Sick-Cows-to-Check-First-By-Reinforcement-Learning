# FarmPulse web app

A small website to show the project: try a cow, simulate a case, and view the results.

- **Backend:** `server.py` (Python standard library and NumPy). It reads the models, simulator code and result tables from `../New-outputs/`.
- **Frontend:** `static/` (plain HTML, CSS and JavaScript, no external libraries). Animations turn off for people who ask their system to reduce motion.
- **Photos:** `static/img/`, from Wikimedia Commons under CC BY-SA. Keep the credits in the page footer and in [`static/img/CREDITS.md`](static/img/CREDITS.md).
- **Data:** `data/` holds the 2-action against 4-action comparison on 10 seeds, and the scripts that made it.

## Two versions

The site shows version 3 or version 4. `versions.json` describes them. Each is a site on its own, with no link to the other. Versions 1 and 2 are no longer in the web app; the notebooks, models and data of all four versions stay in the repository, and [`report/`](../report/) compares the four.

| Version | What is different | Models read from | Local address | Published at |
|---|---|---|---|---|
| 3 | A case ends after 6 normal hours in a row in the data, but at the first normal hour in the simulator | `New-outputs/(1hour)&condition/` | <http://127.0.0.1:8003> | `/v3/` |
| 4 (final) | The data as in version 3, and the simulator remembers how sick the cow has been | `New-outputs/v4/` | <http://127.0.0.1:8002> | `/v4/` and the site's root |

Version 4's Results tab also shows the tables in `../baselines/results/`: the simple baselines, the best possible return, the check on other cows, other vet effects, and how close the simulator is to real cows. Its simulator needs the cow's illness load, which a visitor can't know, so each simulated case draws one from real cows at the same level and about the same case age.

## Run

From the repository folder, each in its own terminal. With no version named, the server starts version 4.

```powershell
python webapp/server.py v4
```

```powershell
python webapp/server.py v3
```

Then open the version's local address from the table.

Or with Docker:

```powershell
docker build -f webapp/Dockerfile -t farmpulse-web .
```

```powershell
docker run --rm -p 127.0.0.1:8002:8000 farmpulse-web
```

```powershell
docker run --rm -p 127.0.0.1:8003:8000 -e FARMPULSE_VERSION=v3 farmpulse-web
```

## Publish for free (GitHub Pages)

GitHub Pages only serves files, so `build_static.py` makes copies that need no server: version 3 in `docs/v3/` and version 4 in `docs/v4/`. `docs/index.html` only sends visitors to version 4. There, `browser/backend.js` answers in the visitor's browser what `server.py` answers locally. Suggestions and cow scoring are the same. Simulation averages differ very slightly, because the random numbers differ.

```powershell
python webapp/build_static.py
```

Run it again after changing the site or the models. Then publish `docs/`: in a repository's **Settings > Pages**, choose **Deploy from a branch**, `main`, `/docs`. Only the repository's admin can do this.

## API

| Address | Returns |
|---|---|
| `/api/suggest?level=3&age=40` | Each agent's suggested action. `level`: 1 Low, 2 Medium, 3 High, 4 Urgent. `age`: hours since the case began (0 to 168). |
| `/api/simulate?level=3&age=40&seed=1` | One example case and the average of 2,000 simulated cases per policy |
| `/api/results` | The result tables shown on the Results tab |
| `POST /api/score` | The priority level and suggestions for a new cow, from her behaviour. Body: `{"previous": [3 to 7 days], "today": day, "age": 0}`, where a day is `{"eating": 7, "walking": 3, "lying": 12, "drinking": 0.3}` in hours (`drinking` is optional). |

The **Add a cow** tab uses `/api/score`. It computes the level the way the notebooks do: each behaviour is compared with the median of the cow's earlier days, and a change of more than 2 robust standard deviations counts. Cows are not saved.

The app is a demonstration, not a validated veterinary tool.
