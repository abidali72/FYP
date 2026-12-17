# Frontend SPA image for sentilliQ.
# Build from the repository root:
#   docker build -f docker/frontend.Dockerfile -t sentilliq-frontend .
FROM node:24-alpine AS build

WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM caddy:2-alpine AS production
COPY docker/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /build/dist /srv

FROM nginx:1.27-alpine
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /build/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
