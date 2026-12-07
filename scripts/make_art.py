import random, math
G = {
"Q":".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#","W":"#...#|#...#|#...#|#.#.#|#.#.#|##.##|#...#",
"E":"#####|#....|#....|####.|#....|#....|#####","N":"#...#|##..#|#.#.#|#..##|#...#|#...#|#...#",
"P":"####.|#...#|#...#|####.|#....|#....|#....","U":"#...#|#...#|#...#|#...#|#...#|#...#|.###.",
"T":"#####|..#..|..#..|..#..|..#..|..#..|..#..","R":"####.|#...#|#...#|####.|#.#..|#..#.|#...#",
"-":".....|.....|.....|#####|.....|.....|.....","L":"#....|#....|#....|#....|#....|#....|#####",
"G":".###.|#...#|#....|#.###|#...#|#...#|.###.","O":".###.|#...#|#...#|#...#|#...#|#...#|.###.",
"X":"#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#","C":".###.|#...#|#....|#....|#....|#...#|.###.",
"H":"#...#|#...#|#...#|#####|#...#|#...#|#...#","I":".###.|..#..|..#..|..#..|..#..|..#..|.###.",
"8":".###.|#...#|#...#|.###.|#...#|#...#|.###.","M":"#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
"S":".####|#....|#....|.###.|....#|....#|####.","+":".....|..#..|..#..|#####|..#..|..#..|.....",
" ":".....|.....|.....|.....|.....|.....|.....",
}
def text_rects(s, x, y, c, dx=0, dy=0):
    out=[]; 
    for i,ch in enumerate(s):
        rows=G[ch].split("|")
        for r,row in enumerate(rows):
            for k,v in enumerate(row):
                if v=="#": out.append(f'<rect x="{x+(i*6+k)*c+dx}" y="{y+r*c+dy}" width="{c}" height="{c}"/>')
    return "".join(out)
def twidth(s,c): return len(s)*6*c-c

W,H=1200,470; HZ=345
random.seed(8)
stars="".join(f'<rect x="{random.randrange(10,W-10)}" y="{random.randrange(8,250)}" width="{s}" height="{s}" fill="#fff" opacity="{random.choice([.35,.6,.9])}"/>' for s in [random.choice([2,2,3]) for _ in range(70)])
# grid floor
vlines="".join(f'<line x1="600" y1="{HZ}" x2="{600+k*140}" y2="{H}" />' for k in range(-12,13))
hl=[HZ+ (H-HZ)*(t**2.2) for t in [0.06,0.14,0.25,0.4,0.6,0.85]]
hlines="".join(f'<line x1="0" y1="{y:.1f}" x2="{W}" y2="{y:.1f}"/>' for y in hl)
# sun stripes
stripes="".join(f'<rect x="560" y="{y}" width="320" height="{h}" fill="#14102b"/>' for y,h in [(268,3),(286,5),(304,7),(322,10)])
word="QWENPUTER-RL"; c=11; wx=(W-twidth(word,c))//2+90; wy=62
sub="GRPO + CHIP-8 + MLX"; sc=5; sx=wx+(twidth(word,c)-twidth(sub,sc))//2; sy=wy+7*c+22
# computer
def computer(x,y):
    P=[]
    P.append(f'<g transform="translate({x},{y})">')
    # shadow
    P.append('<ellipse cx="110" cy="218" rx="105" ry="10" fill="#000" opacity=".35"/>')
    # monitor body
    P.append('<rect x="14" y="0" width="192" height="150" rx="16" fill="#e9dfc6"/>')
    P.append('<rect x="14" y="128" width="192" height="22" rx="10" fill="#cfc4a8"/>')
    P.append('<rect x="30" y="16" width="160" height="108" rx="10" fill="#0b2a2e" stroke="#9c927a" stroke-width="4"/>')
    # screen glow lines
    P.append('<g stroke="#2ee6d6" stroke-opacity=".10" stroke-width="2">'+"".join(f'<line x1="34" y1="{yy}" x2="186" y2="{yy}"/>' for yy in range(22,122,6))+'</g>')
    # pixel face 8px cells, 12x8 grid centered
    face=["..##....##..","..##....##..","............","............",".#........#.","..#......#..","...######..."]
    fx,fy,cs=62,34,8
    for r,row in enumerate(face):
        for k,v in enumerate(row):
            if v=="#": P.append(f'<rect x="{fx+k*cs-6}" y="{fy+r*cs}" width="{cs}" height="{cs}" fill="#2ee6d6"/>')
    # blush
    P.append('<rect x="44" y="82" width="12" height="6" fill="#ff4fa3" opacity=".7"/><rect x="164" y="82" width="12" height="6" fill="#ff4fa3" opacity=".7"/>')
    # power led + floppy slot
    P.append('<circle cx="186" cy="139" r="4" fill="#ff4fa3"/><rect x="48" y="136" width="64" height="5" rx="2" fill="#8d836b"/>')
    # stand
    P.append('<rect x="80" y="150" width="60" height="14" fill="#cfc4a8"/>')
    # keyboard
    P.append('<rect x="10" y="168" width="200" height="40" rx="8" fill="#e9dfc6"/>')
    for r in range(3):
        for k in range(13 if r<2 else 9):
            kx=22+k*14+(0 if r<2 else 28)
            P.append(f'<rect x="{kx}" y="{174+r*10}" width="10" height="7" rx="1.5" fill="#8d836b"/>')
    # antenna with sparkle
    P.append('<rect x="108" y="-18" width="4" height="18" fill="#cfc4a8"/><rect x="102" y="-28" width="16" height="10" fill="#ffd86b"/>')
    P.append('</g>')
    return "".join(P)
logo=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t">
<title id="t">qwenputer-rl logo: a smiling retro computer under a synthwave sun</title>
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d0a24"/><stop offset=".6" stop-color="#2a1160"/><stop offset="1" stop-color="#5b1a78"/></linearGradient>
<linearGradient id="sun" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffe86b"/><stop offset=".55" stop-color="#ff8a5c"/><stop offset="1" stop-color="#e0409a"/></linearGradient>
<linearGradient id="chrome" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff7c2"/><stop offset=".5" stop-color="#ffd86b"/><stop offset=".52" stop-color="#ff8ac2"/><stop offset="1" stop-color="#e0409a"/></linearGradient>
<linearGradient id="floor" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2b0f4d"/><stop offset="1" stop-color="#14102b"/></linearGradient>
<clipPath id="above"><rect x="0" y="0" width="{W}" height="{HZ}"/></clipPath>
</defs>
<rect width="{W}" height="{H}" fill="url(#sky)"/>
{stars}
<g clip-path="url(#above)"><circle cx="720" cy="{HZ}" r="135" fill="url(#sun)"/>{stripes}</g>
<rect x="0" y="{HZ}" width="{W}" height="{H-HZ}" fill="url(#floor)"/>
<g stroke="#e0409a" stroke-width="2" opacity=".85">{vlines}{hlines}<line x1="0" y1="{HZ}" x2="{W}" y2="{HZ}" stroke="#2ee6d6" stroke-width="3"/></g>
<g fill="#2b9fd1" opacity=".95">{text_rects(word,wx,wy,c,6,6)}</g>
<g fill="url(#chrome)">{text_rects(word,wx,wy,c)}</g>
<g fill="#2ee6d6">{text_rects(sub,sx,sy,sc)}</g>
{computer(70,170)}
</svg>'''
open("assets/logo.svg","w").write(logo)

# ---- results chart
CW,CH=1000,600; px0,px1,py0,py1=90,760,150,490
data={ "chip8 after RL":[100]*11, "chip8 before RL":[95,95,95,98,100,90,95,92,75,68,68],
 "plain after RL":[92,90,70,68,62,65,55,60,62,60,60], "plain before RL":[88,75,55,38,22,8,12,20,10,10,10]}
col={"chip8":"#e0409a","plain":"#2b9fd1"}
def X(d): return px0+(d-2)/10*(px1-px0)
def Y(v): return py1-(v/100)*(py1-py0)
g=[]
g.append(f'<rect x="{X(6.5):.1f}" y="{py0-30}" width="{px1-X(6.5)+20:.1f}" height="{py1-py0+30}" fill="#ffffff" opacity=".045"/>')
for v in range(0,101,20):
    g.append(f'<line x1="{px0}" y1="{Y(v):.1f}" x2="{px1+20}" y2="{Y(v):.1f}" stroke="#ffffff" stroke-opacity=".12"/><text x="{px0-12}" y="{Y(v)+4:.1f}" text-anchor="end" fill="#a9a3c9" font-size="13">{v}%</text>')
for d in range(2,13):
    g.append(f'<text x="{X(d):.1f}" y="{py1+24}" text-anchor="middle" fill="#a9a3c9" font-size="13">{d}</text>')
g.append(f'<text x="{(px0+px1)/2:.0f}" y="{py1+50}" text-anchor="middle" fill="#cfcae8" font-size="14">digits per operand</text>')
g.append(f'<text x="{X(9.25):.1f}" y="{py0-14}" text-anchor="middle" fill="#cfcae8" font-size="13" letter-spacing="2">UNSEEN IN TRAINING</text>')
g.append(f'<text x="{X(4):.1f}" y="{py0-14}" text-anchor="middle" fill="#cfcae8" font-size="13" letter-spacing="2">TRAINED ON 2-6</text>')
order=["plain before RL","chip8 before RL","plain after RL","chip8 after RL"]
for name in order:
    m=name.split()[0]; dashed="before" in name; c=col[m]; vals=data[name]
    pts=" ".join(f"{X(d):.1f},{Y(v):.1f}" for d,v in zip(range(2,13),vals))
    da=' stroke-dasharray="7 6"' if dashed else ''
    g.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"{da} stroke-linejoin="round" stroke-linecap="round"><title>{name}</title></polyline>')
    for d,v in zip(range(2,13),vals):
        g.append(f'<circle cx="{X(d):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{c}" stroke="#14102b" stroke-width="2"><title>{name}, {d} digits: {v}%</title></circle>')
    ly=Y(vals[-1])
    g.append(f'<text x="{px1+34}" y="{ly+4:.1f}" fill="#f1eeff" font-size="14">{name} ({vals[-1]}%)</text>')
# legend
lx=px0; ly=102
for i,name in enumerate(order[::-1]):
    m=name.split()[0]; dashed="before" in name; c=col[m]
    xx=lx+i*205
    da=' stroke-dasharray="6 4"' if dashed else ''
    g.append(f'<line x1="{xx}" y1="{ly}" x2="{xx+30}" y2="{ly}" stroke="{c}" stroke-width="3"{da}/><text x="{xx+38}" y="{ly+4}" fill="#f1eeff" font-size="13">{name}</text>')
chart=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CW} {CH}" width="{CW}" height="{CH}" role="img" aria-labelledby="ct cd" font-family="Menlo, Consolas, 'DejaVu Sans Mono', monospace">
<title id="ct">Accuracy by digit length, with and without the CHIP-8 circuit, before and after RL</title>
<desc id="cd">Chip8 after RL scores 100% at every length from 2 to 12 digits. Plain Qwen after RL scores 92% at 2 digits falling to about 60% at 7 to 12 digits. Before RL, chip8 falls from 95% to 68% at 12 digits and plain Qwen falls from 88% to 10%.</desc>
<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#14102b"/><stop offset="1" stop-color="#14102b"/></linearGradient></defs>
<rect width="{CW}" height="{CH}" rx="14" fill="#14102b"/>
<g fill="#2ee6d6">{text_rects("RESULTS",px0,20,5)}</g>
<text x="{px0}" y="76" fill="#a9a3c9" font-size="13">greedy decoding, 40 problems per length (2.5 pts each), Qwen3.5-0.8B on MLX, 100 GRPO steps, one seed</text>
{"".join(g)}
<text x="{px0}" y="{CH-24}" fill="#8f89b3" font-size="12">Chip8 gain is tool selection (subtraction), not new arithmetic; plain gain is mostly brevity. See RESULTS.md for caveats.</text>
</svg>'''
open("assets/results.svg","w").write(chart)
print("ok")
