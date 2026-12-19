ARG BASE_IMAGE=quay.io/fedora/python-313-minimal:latest

# Use a multi-stage build to create a lightweight production image
FROM $BASE_IMAGE as builder

# release: take the last version and add a post if build iteration
# candidate: increment to next minor, add 'rc' with build iteration
# nightly: increment to next minor, add 'a' with build iteration
# alpha: increment to next minor, add 'a' with build iteration
# dev: increment to next minor, add 'dev' with build iteration
ARG GUIDELLM_BUILD_TYPE=dev

# Extra dependencies to install
# all: install all extras
# recommended: install recommended extras
ARG GUIDELLM_BUILD_EXTRAS=all

# Switch to root for installing packages
USER root

# Install Nix and enable flakes without nested sandboxing in the build container.
RUN --mount=type=cache,sharing=locked,target=/var/cache/dnf \
    dnf install -y git nix \
    && printf 'extra-experimental-features = nix-command flakes\nsandbox = false\n' >> /etc/nix/nix.conf

# Set correct build type for versioning
# Configure uv for building guidellm
ENV GUIDELLM_BUILD_TYPE=$GUIDELLM_BUILD_TYPE \
    VIRTUAL_ENV=/opt/app-root \
    UV_PROJECT="/src" \
    UV_LINK_MODE="copy" \
    UV_NO_DEV="1" \
    UV_NO_EDITABLE="1" \
    UV_FROZEN="1" \
    UV_CACHE_DIR="/tmp/uv_cache"

# Copy repository files
# Do this as late as possible to leverage layer caching
COPY / $UV_PROJECT

# Install guidellm
RUN --mount=type=cache,target=$UV_CACHE_DIR \
    --mount=type=cache,target=/nix,sharing=locked \
    nix develop --no-write-lock-file "path:$UV_PROJECT" --command \
        uv sync --active --extra $GUIDELLM_BUILD_EXTRAS

# Prod image
FROM $BASE_IMAGE

# Switch to root for installing packages
USER root

# Install some helpful utilities and deps
RUN --mount=type=cache,sharing=locked,target=/var/cache/dnf \
    dnf install -y --setopt=install_weak_deps=False \
        vi tar rsync ffmpeg-free

# Switch back to unpriv user
# Root group for k8s
USER 1001:0

# Add guidellm bin to PATH
# Change the default save directory for results
ENV HOME="/home/guidellm" \
    GUIDELLM__DEFAULT_RESULTS_DIR="/results"

# Create the user home dir
WORKDIR $HOME

# Ensure that the user home dir can be used by any user
# (OpenShift Pods can't use the cache otherwise)
RUN chgrp -R 0 "$HOME" && chmod -R g=u "$HOME"

# Create a volume for results
VOLUME /results

# Metadata
LABEL io.k8s.display-name="GuideLLM" \
      org.opencontainers.image.description="GuideLLM Performance Benchmarking Container" \
      org.opencontainers.image.source="https://github.com/vllm-project/guidellm" \
      org.opencontainers.image.documentation="https://blog.vllm.ai/guidellm/stable" \
      org.opencontainers.image.license="Apache-2.0"

# Copy the virtual environment from the builder stage
# Do this as late as possible to leverage layer caching
COPY --chown=1001:0 --from=builder /opt/app-root /opt/app-root

ENTRYPOINT [ "/opt/app-root/bin/guidellm" ]
CMD [ "run" ]
