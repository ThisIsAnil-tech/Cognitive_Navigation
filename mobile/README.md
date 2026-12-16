# CogNav Pilot (Android)

A research app for testing the CogNav framework with real drivers. It runs the same engine as the Python package (ported to TypeScript and checked for identical results), and records the data needed for a real-world evaluation in the paper.

**What it does**
- Asks for consent and a short driver profile.
- Gets 2–5 candidate routes from OpenRouteService (fastest, its alternatives, shortest, and one that avoids highways). Ranks them on the phone, with a suitability score and an explanation that is also spoken.
- Gives basic turn-by-turn guidance. If you leave the route for about 8 seconds it reroutes automatically, using a fresh recommendation, so the stress layer can change the advice mid-trip. "Change route" lets you switch manually.
- Records implicit feedback while you drive: reroutes, off-route GPS fixes, and harsh braking or acceleration. At the end it works out which candidate you actually drove and labels the trip full, partial or abandoned. The model learns from that on the phone.
- Shows a 20-second survey after each trip: self-reported stress (ground truth for the stress detector), whether you followed the route, and whether the explanation helped.
- Keeps everything encrypted on the phone (AES-256-GCM, key in the Android keystore). "Export data" creates a JSON file you share yourself. No raw GPS tracks are stored.

**What leaves the phone:** the start and destination go to OpenRouteService, and the approximate start position goes to Open-Meteo for the weather. Nothing else.

## 1. Get an OpenRouteService key (free)
1. Sign up at https://openrouteservice.org/dev/#/signup and create a token in the dashboard.
2. In the app, open **Settings**, paste the key, and tap **Save**.

Each "Find routes" uses 3 directions requests, as does each automatic reroute. The free plan has daily and per-minute limits; check the current numbers on the ORS site. A pilot with a few drivers stays well inside them.

## 2. Build the APK (Windows, no Android Studio needed)
The app uses a native map library, so it **does not run in Expo Go**. Build an installable APK in Expo's cloud instead (free account):

1. Install Node.js LTS from https://nodejs.org (22 or newer).
2. Open a terminal in this folder:
   ```bash
   cd C:\GitHub\Cognitive_Navigation\mobile
   ```
   ```bash
   npm install
   ```
   ```bash
   npm install -g eas-cli
   ```
   ```bash
   eas login
   ```
   ```bash
   eas build -p android --profile preview
   ```
   On the first build, answer **yes** when it offers to create the EAS project and to generate an Android keystore.
3. After 10–20 minutes the build page shows a download link and QR code. Open it on the phone, download the `.apk` and install it. Android will ask you to allow installs from the browser.

**Alternative (local build):** install Android Studio, enable USB debugging on the phone, connect it, then run `npx expo run:android`.

## 3. Use it
1. Open the app, accept the consent screen, and set the profile.
2. In **Settings**, add the ORS key. Optionally set the country code (e.g. `IN`) to limit place search.
3. **Before driving:** search for a destination, or long-press the map. Choose the urgency, tap **Find routes**, pick a route and tap **Start trip**.
4. Mount the phone, keep the app open with the screen on (it keeps the screen awake), and drive.
5. When you arrive, the trip ends by itself. Fill in the survey.
6. Every few days: **Settings → Export data**, and send the file to the researcher.

**Safety:** do not operate the phone while driving. Set the route before you start, or let a passenger do it. Traffic rules and signs always take priority over the app.

## 4. Analyse the pilot
Collect every participant's export file, then run from the repository root:

```bash
python experiments/analyze_pilot.py exports/*.json --out results/pilot
```

This produces `pilot_report.json`, per-trip and per-episode CSVs, and `fig_pilot.pdf`. They contain:
- **Top-1 match:** how often the route actually driven was CogNav's first choice, compared with fastest-route and shortest-route baselines on the same decisions (McNemar test).
- **Stress detection:** precision, recall and F1 of the stress detector against self-reported stress of 4 or more (and 3 or more), plus Spearman correlation.
- **Label check:** agreement between the automatic adherence labels and the "did you follow the route" answers.
- **Learning:** adherence across trips.
- **Explanations:** helpfulness ratings.
- **Speed:** on-device latency.

To try the script before you have real data, generate a clearly synthetic export. **Never mix it with real data.**

```bash
cd mobile && npx tsx tests/sampleExport.ts ../synthetic.json 2 20
```

## Suggested pilot protocol
- **Approval first:** get ethics or IRB approval, or at least written approval from your guide, before recruiting anyone. You collect location-derived data.
- **Participants and duration:** 8–15 drivers who commute regularly, over 2–4 weeks. Aim for 20 or more trips each so the learning curve is visible.
- **Fair comparison:** keep the default settings for everyone. Do not tell drivers which route is "fastest" beyond what the app shows.
- **Reporting:** report n, confidence intervals, and every negative result.

## Limitations to state in the paper
- **Travel times:** ORS gives free-flow estimates, with no live traffic.
- **Road classes:** these come from OpenStreetMap tags, and the flood/weather-exposure factor is 0 because no flood data is used. Weather comes from Open-Meteo.
- **Foreground only:** guidance and recording run only while the app is open. Locking the phone pauses them.
- **Stress signal:** the detector uses driving signals (reroutes, off-route, harsh events), not physiological sensors. The survey provides the ground truth to test it.
- **Matching:** the driven route is matched to candidates with a 40 m tolerance. On dense, parallel streets this can mislabel a trip; the survey question checks this.

## For developers
```bash
npm run typecheck
```
```bash
npm test
```
`npm test` runs the engine parity test against Python and the app-logic tests. To regenerate the parity fixture after changing the Python engine:

```bash
python experiments/export_parity_fixture.py
```

| Path | Contents |
|---|---|
| `src/engine/` | TypeScript port of `cognav/` (fusion 200, drift 300, explanations 400) |
| `src/services/` | Geometry, ORS client and parser, weather, trip recorder and labelling, encrypted storage, study records |
| `src/app/` | Screens: plan, navigate, survey, settings |
| `tests/` | Parity test, app-logic tests, synthetic export generator |
