# Sharing the website

The website needs a Python server that runs PyTorch. Vercel, Netlify, GitHub Pages and Cloudflare Pages only serve static files or short functions, so they cannot run it.

| Situation | Use |
|---|---|
| Presentation on your own computer | `start.command` |
| Phones and laptops in the same Wi-Fi | `share.command` |
| People elsewhere, for an hour or a day | tunnel from your computer |
| Permanent address | Docker on a server |

Browsers give the camera only to secure pages. `http://localhost` counts as secure, every other address needs `https://`. All options below provide it.

## Same Wi-Fi

Open `share.command` (or run `./start.sh --share`). The window shows an address, a 6-digit code and a QR code. The browser warns about the certificate because your computer signed it itself. Choose *Advanced* or *Show details* and continue. University Wi-Fi often blocks connections between devices; a phone hotspot usually works.

## Temporary public address

This keeps the model on your computer and needs no account. Install the tunnel program once with `brew install cloudflared`. Then use two terminal windows:

```bash
./start.sh --public --no-browser                      # prints the access code
cloudflared tunnel --url http://localhost:8000        # prints an https address
```

Send the address and the code to your visitors. The address stops working when you close either window. Cloudflare offers these quick tunnels for testing, without an uptime guarantee. Camera pictures and uploads pass through Cloudflare on their way to your computer, so tell your visitors.

If the start window shows another port than 8000, use that port in the second command.

## Docker on a server

```bash
.venv/bin/python webapp/make_package.py               # creates HUMAN_AI_app.zip (about 125 MB)
```

The package contains the selected model, so nothing has to be trained or downloaded separately. Unpack it on the server and run:

```bash
cd HUMAN_AI
docker build -t human-ai .
docker run -d -p 127.0.0.1:7860:7860 -e HAR_ACCESS_CODE=choose-a-long-code human-ai
```

Put a proxy with a certificate in front of port 7860, for example Caddy: `caddy reverse-proxy --from your-domain.example --to localhost:7860`. Plan for 2 CPU cores and 4 GB of memory.

**Hugging Face Spaces:** create a private or public Docker Space, upload the unpacked files (the model through Git LFS), set `HAR_ACCESS_CODE` as a secret and put `sdk: docker` and `app_port: 7860` in the Space's README header. Open the direct `...hf.space` address, because the site refuses to run inside a frame. Hugging Face's documentation says that Docker Spaces need a paid plan. Check the current conditions first.

The Dockerfile has not been built yet, because Docker is not installed on the development computer. The same package was installed and run without Docker.

## Limits that protect the server

| Setting | Default | In Docker |
|---|---|---|
| `HAR_ACCESS_CODE` | none on localhost, random with `--share` or `--public` | random, printed in the log |
| `HAR_MAX_UPLOAD_MB` | 300 | 100 |
| `HAR_MAX_LIVE` (cameras at the same time) | 4 | 1 |
| video length | 120 s | 120 s |
| parallel video analyses | 2 | 2 |

Uploaded videos are deleted right after the analysis. Camera pictures stay in memory for 2.5 seconds and are never written to disk.
