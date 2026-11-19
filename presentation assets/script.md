# FLICKER — Capstone Keynote

*Modelled on the cadence of the WWDC 2025 transcript: relaxed, flowing, mid-length sentences, built around narrating a live demo on screen. The connective tissue is "so you can," "now I can," "I'll just," "and when I." Read it conversationally, like you're walking someone through the product — not like you're reciting. Bracketed lines are slide / screen cues. Target ≈ 13 min.*

---

## 0 — Opening *(≈ 1:00)*

[SLIDE: title — **FLICKER** — over a quiet starfield.]

Good morning, and welcome. Thanks so much for being here.

So, a quick bit about me before we get into it. For as long as I can remember, I've been fascinated by space. When I was little I wanted to be an astronaut, and even though that changed over the years, the fascination never really went anywhere. I'd just follow along on my own time — reading about missions, about the physics of it all — because I couldn't help it.

And over time that turned into a second interest sitting right next to it, which is computer science, because the thing about modern astronomy is that it doesn't really look at one star at a time anymore. It looks at the entire sky, and that turns it into one of the biggest data problems out there. So today I want to show you a project that lives right where those two interests meet, FLICKER.

[SLIDE: TESS satellite.]

And to do that, I need to start with a satellite.

---

## 1 — The problem *(≈ 2:15)*

[SLIDE: TESS sweeping the sky.]

This is TESS, NASA's Transiting Exoplanet Survey Satellite. For about four years, TESS photographed nearly the whole sky, taking an image of each region every few minutes. And from those images, you can pull out a measurement of how bright each star is over time, which we call a light curve.

[SLIDE: a light curve — flat, then a small dip, then flat. Label: "a transit."]

So here's a light curve. Most of the time the star's brightness is flat, but every so often you get a little dip like this one. That dip happens when a planet passes in front of its star and blocks a sliver of the light, and we call it a transit. Find the dip, and you've found a planet. That's how most of the planets we know about were discovered.

[SLIDE: the count climbing into the millions.]

The problem is just the sheer scale of it. TESS produces millions of these signals, and only a tiny fraction are actually planets. The rest are other kinds of stars, or instrument glitches, or plain noise. A trained person can tell them apart, but no person can sit and look through millions of curves, so this is a job that really has to be automated.

[SLIDE: a lab full of servers.]

And the professionals have done exactly that. The best system out there is a model called Astronet-Triage-v2, built by a team at MIT and Google, and it's fantastic work. But it was built the way professional research gets built, with a big expert team and serious computing resources behind it.

[SLIDE: one ordinary desktop PC.]

So what got me curious is this. The data TESS produces is completely free — anyone can download it from NASA. Which means the only real thing standing between a curious person and a genuine contribution to this field is the computer sitting on their desk. And I wanted to see if I could close that gap.

---

## 2 — The research question *(≈ 0:40)*

[SLIDE: the question, full screen.]

So that turned into one research question, which is this:

> **How can a machine learning network learn to identify exoplanet candidates from TESS data, and do so on consumer hardware?**

Not in a lab, and not on a supercomputer — on a computer a regular person could actually own. And the answer I built is called FLICKER. Let me show it to you.

---

## 3 — The demo *(≈ 3:30)*

[SLIDE: **FLICKER**, then cut to the actual interface / a screen recording.]

So FLICKER is a neural network that reads a light curve and tells you what it's looking at, and I've got it running right here. Say I'm a researcher and I've got this one signal in front of me — this is real data from a real star — and I want to know whether there's a planet here or whether it's just noise. Normally that's a judgment call for an expert with time on their hands. But with FLICKER, I'll just load the curve in.

[SCREEN: the raw curve loads, then visibly folds down into a clean shape.]

And the first thing it does is fold the data. A raw light curve is long and messy and a different length for every star, so FLICKER takes all the dips, stacks them on top of each other as if they happened in a single orbit, and averages them into one clean shape. We call that phase folding, and it's a big part of what keeps the whole thing small enough to run on a normal machine.

[SCREEN: five views appear side by side.]

Now from that one shape, FLICKER builds five different views of the same event, and the easiest way to think about it is like reading a book at five different zoom levels. So this first one is the whole story at once, this one's a single page — the transit up close — and these last three are the detail shots that catch the fakes, like a second eclipse hiding in the data, or two transits that don't quite match. A real planet looks right across all five views, and a fake will usually slip up in at least one.

[SCREEN: a verdict appears — "Candidate."]

And when I run it, FLICKER reads all five at once and gives me its verdict, right there. It's telling me this one's a candidate, worth a closer look. So a call that might've taken an expert a few minutes just happened instantly.

[SCREEN: feed in a folder of many curves; results stream in.]

But where it gets useful is at scale. So instead of one curve, I'll point FLICKER at a whole folder of them, and now it's sorting through the entire pile and handing me back just the handful worth my attention. That's the whole idea — take an impossible stack of millions, and turn it into a short list a human can actually work through.

[SLIDE: four labels — E, S, B, J.]

And it isn't just planet or not-planet. FLICKER sorts each signal into one of four buckets, so a promising candidate, a one-off transit, a binary star, or junk — which gives whoever's using it a lot more to work with.

---

## 4 — The lineup *(≈ 1:30)*

[SLIDE: **The FLICKER Choir** — Solo · Baritone · Soprano.]

Now I've designed it so you can pick the version that fits your situation, and there are three of them. I call them the Choir.

[SLIDE: **Solo.**]

So this first one is Solo. It's a single model, it barely uses any memory, and it'll run on just about anything — a laptop, a phone, even a Raspberry Pi.

[SLIDE: **Baritone.**]

Then there's Baritone, which runs ten models at once and averages them together. It's the steady, reliable one, and it's the best all-rounder of the three.

[SLIDE: **Soprano.**]

And Soprano is the eager one. If even one of those ten models thinks it sees a planet, Soprano flags it, so it catches almost everything. You'll get a few more false alarms, but since a human's going to review the shortlist anyway, that's a trade worth making — because the one thing you really can't afford is to miss a real planet.

[SLIDE: all three together.]

So it's the same network, just three different personalities, and you pick based on the hardware you've got and what matters most for what you're doing.

---

## 5 — Performance *(≈ 1:45)*

[SLIDE: "Performance."]

So let's talk about how it actually performs, because this is where the consumer hardware part really pays off.

[SLIDE: **25,000** signals.]

FLICKER learned from about twenty-five thousand human-reviewed signals, which is the very same dataset the professional model used, so it's a fair comparison.

[SLIDE: **91% → 97%** recall.]

And on signals it had never seen before, Solo correctly catches around ninety-one percent of the real candidates, and Soprano pushes that up to about ninety-seven. In planet hunting that's the number you care about most, because a missed planet is basically gone for good.

[SLIDE: **4.4 minutes** / **46 MB.**]

But here's the part I'm most proud of. Training a complete model takes about four and a half minutes, and all ten together take under forty-five. And while it's training, it only uses forty-six megabytes of graphics memory — not gigabytes, megabytes — which is less than a single photo on your phone.

[SLIDE: **~6,000 / second.**]

And once it's trained, it'll sort almost six thousand candidates a second, so it gets through the entire dataset in under five seconds.

[SLIDE: a gaming PC under a desk.]

And every single one of those numbers came off one mid-range gaming computer sitting under my desk. So the answer to that question I asked at the start — can this run on a normal machine — turns out to be a pretty clear yes.

---

## 6 — What it took *(≈ 2:00)*

[SLIDE: **Thinking · Communication · Personal & Social.**]

So those are the results, but I want to be honest with you, because the model itself isn't really the part I'm proudest of. It's what building it taught me, and that lines up with three competencies I was asked to reflect on.

[SLIDE: **Thinking.**]

The first one is thinking. I came into this knowing essentially nothing about machine learning, and at one point my model looked like it was training perfectly — no errors, nothing wrong on the surface — but it was quietly being fed broken data, because a bug was hiding part of the signal it was supposed to be learning from. And nothing told me that. So finding it meant making a guess, testing it, being wrong, and going again, which is what reasoning like a scientist actually feels like. It's not knowing the answer, and refusing to fake it.

[SLIDE: **Communication.**]

The second is communication. This project produced a full research paper, and I had to write it for two audiences at the same time — people who work in the field, and people like a lot of you who are experts in other things. And learning to explain something like a neural network clearly, without dumbing it down, was honestly harder than building it. This presentation is that same skill, because if I can't make you see why a flickering star is exciting, then I probably don't understand it well enough myself yet.

[SLIDE: **Personal & Social.**]

And the third is personal and social. Nobody assigned me this, and there was no teacher walking me through it, so I had to decide I was the kind of person who finishes a hard thing on my own, over months, through the parts where nothing works. And underneath all of it was something I actually care about, which is that science shouldn't be locked away behind expensive equipment. Building something a curious person with an ordinary computer could really use says something about the kind of community I want to be a part of.

---

## 7 — Where it goes *(≈ 1:00)*

[SLIDE: "Next."]

So where does this go from here. FLICKER isn't finished — TESS is still observing, there's new sky to learn from, and there's a clear next step to sharpen the calls it currently finds hardest.

[SLIDE: "Computer Science · Astrophysics."]

But the bigger picture is where I'm headed, which is university for computer science, with astrophysics right alongside it. And everything this project asked of me — the neural networks, the huge messy datasets, the patience to reason carefully about a system you can't fully see — is the exact foundation those fields are built on. The AI everyone's talking about right now runs on the same ideas I taught myself here. So this wasn't a detour for me. It was really step one.

---

## 8 — Close *(≈ 0:30)*

[SLIDE: a single light curve, dipping once.]

So that's FLICKER. It started with a question about whether a normal computer could find planets, and it turned into something that catches that little flicker fast, cheaply, and on hardware anyone could own.

[SLIDE: **FLICKER.**]

It came from a question, and from a kid who just never stopped looking up. Thank you so much — and I'm happy to take any questions.

[SLIDE: black.]