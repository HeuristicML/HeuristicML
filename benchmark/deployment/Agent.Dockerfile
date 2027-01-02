# A clean, offline author image. Terminus 2 normally installs these at setup.
ARG RUNTIME=hlbench:1
FROM ${RUNTIME}
RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema && rm -rf /var/lib/apt/lists/*
WORKDIR /work
