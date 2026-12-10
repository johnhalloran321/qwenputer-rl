---
layout: default
title: Home
---

<p><img src="{{ '/assets/logo.png' | relative_url }}" alt="qwenputer-rl logo: a smiling retro computer under a synthwave sun" style="max-width:100%"></p>

Notes on reinforcement-learning experiments with [Qwenputer](https://github.com/divagr18/qwenputer), ported to MLX. Code and raw results: [github.com/johnhalloran321/qwenputer-rl](https://github.com/johnhalloran321/qwenputer-rl). Unofficial; not affiliated with the Qwenputer author.

## Posts

<ul>
{% for post in site.posts %}
  <li><a href="{{ post.url | relative_url }}">{{ post.title }}</a> <small>({{ post.date | date: "%Y-%m-%d" }})</small></li>
{% endfor %}
</ul>
