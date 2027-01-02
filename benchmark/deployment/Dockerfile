# One trusted interpreter and two unprivileged filesystem roots in a single
# Harbor allocation. Hard links share the immutable toolchain between shells.
ARG RUNTIME=hlbench:1
FROM ${RUNTIME}
RUN set -eu; cd /; mkdir -p /sandbox/dev /sandbox/tmp /sandbox/var/tmp; \
    cp -a usr bin sbin lib etc /sandbox/; \
    if test -e lib64; then cp -a lib64 /sandbox/; fi; \
    cp -al /sandbox /background
COPY --chmod=0444 hlbench/method_guard.py /sandbox/usr/local/lib/python3.11/sitecustomize.py
COPY --chmod=0444 hlbench/method_guard.py /background/usr/local/lib/python3.11/sitecustomize.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/benchmark
WORKDIR /opt/benchmark
