# Blog source (GitHub Pages)

Plain Jekyll site using the default GitHub Pages theme (`minima`); no extra plugins.

## Enable

Repo Settings > Pages > Build and deployment > Source: Deploy from a branch > Branch: `main`, folder `/docs` > Save.
The site is then served at https://johnhalloran321.github.io/qwenputer-rl/ (matches `baseurl` in `_config.yml`).

## Preview locally (optional)

Needs Ruby and bundler; nothing here installs anything globally.

```bash
cd docs
bundle config set --local path vendor/bundle   # keep gems local to this folder
bundle install
bundle exec jekyll serve --baseurl /qwenputer-rl   # http://127.0.0.1:4000/qwenputer-rl/
```

Add `docs/vendor/` and `docs/_site/` to `.gitignore` if you preview.

## Layout

- `_config.yml`, `index.md`: site config and post list
- `_posts/YYYY-MM-DD-title.md`: posts
- `assets/`: images (copied from `../assets/`; `heldout.png` is made by `../scripts/make_heldout_chart.py`)
