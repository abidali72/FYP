"""Publisher extraction through the normal claim verification pipeline."""

import httpx
from app.services.news_scraper import PublisherNewsScraper
from app.services.url_fetcher import UrlFetcherService
from app.services.verification_service import EvidenceVerificationService

from shared.contracts.verification import NewsCoverageArticle, NewsVerificationSourceResult


def test_feed_translation_prioritizes_relevant_stories_and_preserves_cache() -> None:
    class Translator:
        def is_available(self) -> bool:
            return True

        def translate_texts(self, texts: list[str]) -> list[str]:
            assert len(texts) == 6
            return ["Translated"] * len(texts)

    scraper = PublisherNewsScraper(timeout_seconds=5, urdu_translator=Translator())
    articles = [
        NewsCoverageArticle(title="آج کا موسم", url=f"https://example.org/weather/{i}")
        for i in range(50)
    ]
    articles.append(NewsCoverageArticle(title="اسلام آباد", url="https://example.org/capital-city"))
    assert scraper._translate_feed_matches(articles, ["Lahore schools"], "") == articles
    result = scraper._translate_feed_matches(
        articles, ["Weather in the capital city"], "اسلام آباد"
    )
    assert result[-1].title == "Translated"
    assert sum(item.title == "Translated" for item in result) == 6
    assert articles[-1].title == "اسلام آباد"


def test_publisher_news_is_ranked_and_cited_when_search_is_unavailable() -> None:
    claim = "Geneva transport authorities denied that commuter bridges collapsed overnight."
    passage = (
        "Geneva transport authorities denied that commuter bridges collapsed overnight. "
        "Inspectors confirmed that all central railway crossings were open on Monday."
    )
    guardian_url = "https://www.theguardian.com/world/geneva-bridges"
    visited: list[str] = []
    include_google_alias = False

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        if request.url.host == "news.google.com" and include_google_alias:
            return httpx.Response(
                200,
                text="""<rss><channel><item>
                <title>Geneva denies commuter bridges collapsed - The Guardian</title>
                <link>https://news.google.com/rss/articles/opaque</link>
                <source>The Guardian</source>
                </item></channel></rss>""",
            )
        if request.url.path == "/world/rss":
            return httpx.Response(
                200,
                text=f"""<rss><channel>
                <item><title>Geneva denies commuter bridges collapsed</title>
                <link>{guardian_url}?utm_source=rss</link></item>
                <item><title>A film festival opened in Sydney</title>
                <link>https://www.theguardian.com/film/sydney</link></item>
                <item><title>Update on Geneva commuter bridges</title>
                <link>{guardian_url}</link></item>
                </channel></rss>""",
            )
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if request.url.path == "/world/geneva-bridges" and request.url.query:
            return httpx.Response(302, headers={"Location": guardian_url})
        if str(request.url) == guardian_url:
            return httpx.Response(
                200,
                html=f"""<html><head>
                <title>Site name</title>
                <meta property="og:title" content="Geneva denies commuter bridges collapsed">
                <meta name="author" content="Editor Name">
                <meta property="article:published_time" content="2026-12-06T08:00:00Z">
                </head><body><main>
                <p>Welcome to our regional news portal. Keep reading for more stories.</p>
                <div class="article-body-commercial-selector">
                <p>{passage}</p><p>{passage}</p>
                <div class="related-articles"><p>Subscribe to our weekly newsletter.</p></div>
                </div></main></body></html>""",
            )
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)

    def client() -> httpx.Client:
        return httpx.Client(transport=transport)

    def resolve_public(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=resolve_public
        ),
    )
    verification = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_open_news_rag=True,
        client_factory=client,
        publisher_scraper=scraper,
    )
    result = verification.verify(text=claim, include_title_as_claim=False)

    assert result.news_coverage.provider == "publisher_rss"
    assert len(result.news_coverage.articles) == 1
    story = result.news_coverage.articles[0]
    assert story.author == "Editor Name"
    assert story.published_at == "2026-12-06T08:00:00Z"
    assert story.description == passage
    assert story.url == guardian_url
    assert any(
        evidence.url == guardian_url
        and evidence.provider == "Publisher article"
        and evidence.snippet == passage
        for evidence in result.evidence_passages
    )
    assert all("/film/sydney" not in url for url in visited)

    include_google_alias = True
    combined = verification.verify(text=claim, include_title_as_claim=False, skip_cache=True)
    assert [article.url for article in combined.news_coverage.articles] == [guardian_url]

    own_article = verification.verify(
        text=claim, source_url=f"{guardian_url}?fbclid=tracked", include_title_as_claim=False
    )
    assert own_article.news_coverage.articles == []


def test_publisher_reader_keeps_sections_for_distinct_claims() -> None:
    url = "https://www.theguardian.com/world/local-updates"
    bridge = "Zurich inspectors reopened the downtown bridge after engineers completed inspections."
    clinic = "Geneva health officials opened a pediatric clinic in Plainpalais."
    context = (
        "Officials released the report on Monday and said the schedule was based on "
        "independent estimates published as part of the city's quarterly planning review. "
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        return httpx.Response(
            200,
            html=(f"<article><p>{bridge}</p><p>{context * 5}</p><p>{clinic}</p></article>"),
        )

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def public_address(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    article = NewsCoverageArticle(title="Regional updates", url=url)
    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=public_address
        ),
    )
    _, labels, excerpts = scraper.enrich(
        NewsVerificationSourceResult(status="available", articles=[article]),
        (),
        [bridge, clinic],
        None,
    )
    assert labels[url] == "Publisher article"
    assert any(bridge in passage for passage in excerpts[url])
    assert any(clinic in passage for passage in excerpts[url])


def test_general_public_news_domain_reading_and_bert_chunk_ranking() -> None:
    bbc_url = "https://www.bbc.com/news/world-europe-123456"
    opaque_url = "https://news.google.com/rss/articles/opaque-token"
    target_claim = "The World Health Organization ended the COVID-19 emergency phase in May 2023."
    relevant_para = (
        "In May 2023, WHO leadership officially declared that COVID-19 no longer constituted "
        "a public health emergency of international concern after more than three years."
    )
    filler_para = "Background travel advisories were periodically updated across regional airports."

    class _FakeBertEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            vectors = []
            for item in texts:
                low = item.lower()
                if "who" in low or "world health" in low or "may 2023" in low:
                    vectors.append([1.0, 0.0])
                else:
                    vectors.append([0.0, 1.0])
            return vectors

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if str(request.url) == bbc_url:
            return httpx.Response(
                200,
                html=(
                    "<html><head><title>WHO emergency announcement</title></head>"
                    f"<body><article><p>{filler_para}</p><p>{relevant_para}</p>"
                    "</article></body></html>"
                ),
            )
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def public_address(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=public_address
        ),
        sentence_embedder=_FakeBertEmbedder(),
    )
    res, labels, excerpts = scraper.enrich(
        NewsVerificationSourceResult(
            status="available",
            articles=[
                NewsCoverageArticle(title="Opaque item", url=opaque_url),
                NewsCoverageArticle(title="WHO declaration", url=bbc_url, source_name="BBC"),
            ],
        ),
        (),
        [target_claim],
        None,
    )
    assert labels[bbc_url] == "Publisher article"
    assert any("May 2023" in chunk for chunk in excerpts[bbc_url])
    assert any(art.url == bbc_url and "May 2023" in (art.description or "") for art in res.articles)


def test_aljazeera_fallback_and_targeted_lead_discovery() -> None:
    """Direct 502 on Al Jazeera falls back cleanly to public site-scoped RSS + BBC alias."""
    claim = "United Nations security envoys met in Doha to discuss Red Sea shipping routes."

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "aljazeera.com/xml/rss/all.xml" in url:
            return httpx.Response(502, text="Upstream reset")
        if "feeds.bbci.co.uk" in url:
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    "<title>UN envoys discuss Red Sea shipping corridors in Doha</title>"
                    "<link>https://www.bbc.com/news/world-middle-east-999</link>"
                    "</item></channel></rss>"
                ),
            )
        if "news.google.com/rss/search" in url and "site:aljazeera.com" in url:
            return httpx.Response(
                200,
                text=(
                    "<rss><channel>"
                    "<item>"
                    "<title>UN envoys open Red Sea shipping talks in Doha - Al Jazeera</title>"
                    "<link>https://news.google.com/rss/articles/aj-doha-lead</link>"
                    "<pubDate>Sun, 06 Dec 2026 12:00:00 GMT</pubDate>"
                    '<source url="https://www.aljazeera.com">Al Jazeera</source>'
                    "<description>&lt;p&gt;Al Jazeera lead on Doha shipping talks.&lt;/p&gt;"
                    "</description>"
                    "</item>"
                    "<item>"
                    "<title>Unrelated tabloid story about Doha - Other Outlet</title>"
                    "<link>https://other.example/tabloid</link>"
                    '<source url="https://other.example">Other Outlet</source>'
                    "</item>"
                    "</channel></rss>"
                ),
            )
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    scraper = PublisherNewsScraper(timeout_seconds=2, client_factory=client)
    bbc_items = scraper._feed_articles("bbc.co.uk")
    assert len(bbc_items) == 1
    assert bbc_items[0].url == "https://www.bbc.com/news/world-middle-east-999"

    discovered = scraper.discover([claim])
    aj_leads = [a for a in discovered if a.source_name == "Al Jazeera"]
    assert len(aj_leads) == 1
    assert aj_leads[0].title == "UN envoys open Red Sea shipping talks in Doha"
    assert "Doha shipping talks" in (aj_leads[0].description or "")

    enriched, labels, _ = scraper.enrich(
        NewsVerificationSourceResult(status="available", articles=[]),
        discovered,
        [claim],
        None,
    )
    assert any(a.source_name == "Al Jazeera" for a in enriched.articles)
    assert labels["https://news.google.com/rss/articles/aj-doha-lead"] == "Al Jazeera lead"


def test_dawn_pakistan_rss_deep_body_matching_and_story_content_scraping() -> None:
    dawn_url = (
        "https://www.dawn.com/news/2049896/"
        "govt-cuts-diesel-price-by-rs4-per-litre-keeps-petrol-price-unchanged"
    )
    deep_claim = (
        "OGRA confirmed that monthly high-speed diesel reserves in Karachi depots "
        "remained sufficient for twenty-eight days of national consumption."
    )
    lead_filler = (
        "ISLAMABAD: Federal finance officials reviewed fortnightly petroleum pricing "
        "benchmarks with energy regulators on Tuesday evening. "
    ) * 12

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://www.dawn.com/feeds/pakistan":
            return httpx.Response(
                200,
                text=f"""<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
                <channel><item>
                <title>Govt cuts diesel price by Rs4 per litre, keeps petrol price unchanged</title>
                <link>{dawn_url}</link>
                <pubDate>Tue, 08 Dec 2026 22:26:14 +0500</pubDate>
                <author>none@none.com ()</author>
                <description><![CDATA[<div class="raw-html-embed-wrapper">
                <script type="text/plain" class="raw-html-source">
                <div class="fpw-root">Secret Widget Markup</div></script></div>
                <p>{lead_filler}</p><p>{deep_claim}</p>
                <p>Published in Dawn, December 8th, 2026</p>]]></description>
                <content:encoded><![CDATA[<div class="raw-html-embed-wrapper">
                <script type="text/plain" class="raw-html-source">
                <div class="fpw-root">Secret Widget Markup</div></script></div>
                <p>{lead_filler}</p><p>{deep_claim}</p>
                <p>Published in Dawn, December 8th, 2026</p>]]></content:encoded>
                </item></channel></rss>""",
            )
        if "news.google.com/rss/search" in url and "site:dawn.com" in url:
            return httpx.Response(
                200,
                text="""<rss><channel><item>
                <title>Govt cuts diesel price by Rs4 per litre,
                keeps petrol price unchanged - Dawn</title>
                <link>https://news.google.com/rss/articles/dawn-opaque-dup</link>
                <source url="https://www.dawn.com">Dawn</source>
                </item></channel></rss>""",
            )
        if url == "https://www.dawn.com/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if url == dawn_url:
            return httpx.Response(
                200,
                html=f"""<html><head>
                <title>Dawn News</title>
                <meta property="og:title"
                 content="Govt cuts diesel price by Rs4 per litre, keeps petrol price unchanged">
                <meta name="author" content="Dawn Business Desk">
                <meta property="article:published_time" content="2026-12-08T22:26:14+05:00">
                </head><body>
                <p>Navigation teaser that should not replace story content.</p>
                <div class="raw-html-embed-wrapper">
                <script type="text/plain">Widget boilerplate</script></div>
                <div class="story__content flow-root">
                <p>{lead_filler}</p><p>{deep_claim}</p>
                </div></body></html>""",
            )
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def resolve_public(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=resolve_public
        ),
    )
    verification = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_open_news_rag=True,
        client_factory=client,
        publisher_scraper=scraper,
    )
    result = verification.verify(text=deep_claim, include_title_as_claim=False)

    assert len(result.news_coverage.articles) == 1
    story = result.news_coverage.articles[0]
    assert story.url == dawn_url
    assert story.source_name == "Dawn"
    assert story.author == "Dawn Business Desk"
    assert "Secret Widget Markup" not in (story.description or "")
    assert "Published in Dawn" not in (story.description or "")
    assert any(
        ev.url == dawn_url
        and ev.provider == "Publisher article"
        and "Karachi depots" in ev.snippet
        and "Secret Widget Markup" not in ev.snippet
        for ev in result.evidence_passages
    )


def test_dawn_news_sitemap_parsing_and_rss_priority_deduplication() -> None:
    rss_url = "https://www.dawn.com/news/2049855/parliament-resolution"
    sitemap_only_url = "https://www.dawn.com/news/2049901/ali-wazir-sentenced"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://www.dawn.com/feeds/pakistan":
            return httpx.Response(
                200,
                text=f"""<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
                <channel><item>
                <title>Joint sitting of Parliament approves KP governor rule resolution</title>
                <link>{rss_url}</link>
                <pubDate>Tue, 08 Dec 2026 17:00:00 +0500</pubDate>
                <content:encoded><![CDATA[<p>ISLAMABAD: A joint sitting of Parliament
                approved the KP resolution on Tuesday.</p>]]></content:encoded>
                </item></channel></rss>""",
            )
        if url == "https://www.dawn.com/feeds/sitemap":
            return httpx.Response(
                200,
                text=f"""<?xml version="1.0" encoding="UTF-8"?>
                <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
                        xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
                  <url>
                    <loc>https://www.dawn.com/pakistan</loc>
                    <lastmod>2026-12-08</lastmod>
                  </url>
                  <url>
                    <loc>https://dawn.com/news/2049855</loc>
                    <news:news>
                      <news:publication_date>2026-12-08T17:00:00+05:00</news:publication_date>
                      <news:title>Duplicate Sitemap Title</news:title>
                    </news:news>
                  </url>
                  <url>
                    <loc>{sitemap_only_url}</loc>
                    <news:news>
                      <news:publication_date>2026-12-08T22:40:25+05:00</news:publication_date>
                      <news:title>Ali Wazir sentenced to 5 years in jail in Jamshoro case
                      </news:title>
                    </news:news>
                  </url>
                </urlset>""",
            )
        return httpx.Response(404)

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    items = scraper._feed_articles("dawn.com")
    assert [item.url for item in items] == [rss_url, sitemap_only_url]
    assert "ISLAMABAD: A joint sitting" in (items[0].description or "")
    assert items[1].source_name == "Dawn"
    assert items[1].published_at == "2026-12-08T17:40:25+00:00"

    matched = scraper.discover(["Ali Wazir sentenced to 5 years in jail in Jamshoro case."])
    assert any(item.url == sitemap_only_url for item in matched)


def test_dawn_pakistan_section_supplies_article_text_to_claim_verification() -> None:
    claim = "The Federal Constitutional Court will set up permanent provincial registries."
    dawn_url = "https://www.dawn.com/news/123456/provincial-court-registries"
    visited: list[str] = []

    def story(href: str, title: str, details: str = "") -> str:
        return (
            f'<article class="story"><h2 class="story__title">'
            f'<a class="story__link" href="{href}">{title}</a></h2>{details}</article>'
        )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        visited.append(url)
        if url == "https://www.dawn.com/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if url == "https://www.dawn.com/pakistan":
            card = story(
                "/news/123456/provincial-court-registries?utm_source=homepage#top",
                "Federal <strong>Constitutional Court</strong> plans expansion",
                '<div class="story__excerpt">Permanent provincial registries are planned.</div>'
                '<time datetime="2026-12-08T10:30:00+05:00"></time>',
            )
            return httpx.Response(
                200,
                html=(
                    f"<aside>{story('/news/1/sidebar', claim)}</aside><main>{card}"
                    f'<div class="bg-beige-300">{story("/news/2/branded", claim)}</div>'
                    f"{story('https://images.dawn.com/news/3', claim)}"
                    f"{story('/pakistan', claim)}"
                    f"{story('/news/123456', 'Duplicate story')}</main>"
                ),
            )
        if url == dawn_url:
            return httpx.Response(
                200,
                html=(
                    '<div class="story__content">'
                    "<p>The Federal Consti&shy;tutional Court will set up permanent provincial "
                    "registries. Officials said the new offices would hear cases in all four "
                    "provincial capitals.</p><p>Published in Dawn, December 8th, 2026</p></div>"
                ),
            )
        return httpx.Response(503)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0,
            client_factory=client,
            resolver=lambda *_: [(0, 0, 0, "", ("93.184.216.34", 443))],
        ),
    )
    verification = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_open_news_rag=True,
        client_factory=client,
        publisher_scraper=scraper,
    )
    result = verification.verify(text=claim, include_title_as_claim=False)

    dawn_story_requests = [
        url
        for url in visited
        if url.startswith(("https://www.dawn.com/news/", "https://images.dawn.com/news/"))
    ]
    assert dawn_story_requests == [dawn_url]
    assert [article.url for article in result.news_coverage.articles] == [dawn_url]
    article = result.news_coverage.articles[0]
    assert article.title == "Federal Constitutional Court plans expansion"
    assert article.published_at == "2026-12-08T05:30:00+00:00"
    assert any(
        passage.publisher == "Dawn"
        and passage.url == dawn_url
        and passage.provider == "Publisher article"
        and claim in passage.snippet
        and "provincial capitals" in passage.snippet
        and "Published in Dawn" not in passage.snippet
        for passage in result.evidence_passages
    )

    same_article = verification.verify(
        text=claim,
        source_url="https://dawn.com/news/123456?utm_source=rss",
        include_title_as_claim=False,
    )
    assert not same_article.news_coverage.articles


def test_dawn_rss_full_body_fallback_when_article_page_is_blocked() -> None:
    dawn_url = "https://www.dawn.com/news/2049883/kurram-border-clashes"
    claim = (
        "Four security personnel were martyred during an exchange of fire with "
        "militants along the Pak-Afghan border in Kurram district."
    )
    body = (
        f"<p>{claim}</p>"
        "<p>Military spokespersons confirmed eleven militants were killed during the "
        "subsequent clearance operation in the border sector.</p>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://www.dawn.com/feeds/pakistan":
            return httpx.Response(
                200,
                text=f"""<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
                <channel><item>
                <title>Four soldiers martyred in Kurram border clashes: ISPR</title>
                <link>{dawn_url}</link>
                <content:encoded><![CDATA[{body}]]></content:encoded>
                </item></channel></rss>""",
            )
        if url == "https://www.dawn.com/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if url in {"https://www.dawn.com/pakistan", dawn_url}:
            return httpx.Response(403, text="Cloudflare challenge")
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def public_address(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=public_address
        ),
    )
    discovered = scraper.discover([claim])
    assert any(item.url == dawn_url for item in discovered)

    enriched, labels, passages = scraper.enrich(
        NewsVerificationSourceResult(status="available", articles=[]),
        discovered,
        [claim],
        None,
    )
    assert labels[dawn_url] == "Publisher article"
    assert any("Kurram district" in p for p in passages[dawn_url])
    assert any(
        art.url == dawn_url and "Kurram district" in (art.description or "")
        for art in enriched.articles
    )


def test_dawn_site_lead_fallback_when_feeds_miss_older_story() -> None:
    claim = "Pakistan State Bank held the key policy rate steady at twelve percent."

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "news.google.com/rss/search" in url and "site:dawn.com" in url:
            return httpx.Response(
                200,
                text="""<rss><channel>
                <item>
                <title>Pakistan State Bank keeps key policy rate steady at 12pc - Dawn</title>
                <link>https://news.google.com/rss/articles/dawn-sbp-lead</link>
                <pubDate>Tue, 08 Dec 2026 11:00:00 GMT</pubDate>
                <source url="https://www.dawn.com">Dawn</source>
                <description>&lt;p&gt;Dawn lead on State Bank policy rate decision.&lt;/p&gt;
                </description>
                </item>
                <item>
                <title>Unrelated policy rate rumor - Other Outlet</title>
                <link>https://other.example/rate</link>
                <source url="https://other.example">Other Outlet</source>
                </item>
                </channel></rss>""",
            )
        if "dawn.com/feeds/" in url:
            return httpx.Response(503, text="Feed unavailable")
        return httpx.Response(404)

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    discovered = scraper.discover([claim])
    dawn_leads = [a for a in discovered if a.source_name == "Dawn"]
    assert len(dawn_leads) == 1
    assert dawn_leads[0].title == "Pakistan State Bank keeps key policy rate steady at 12pc"

    enriched, labels, _ = scraper.enrich(
        NewsVerificationSourceResult(status="available", articles=[]),
        discovered,
        [claim],
        None,
    )
    assert any(a.source_name == "Dawn" for a in enriched.articles)
    assert labels["https://news.google.com/rss/articles/dawn-sbp-lead"] == "Dawn lead"


def test_pakistani_channels_rss_sitemaps_and_multi_channel_clustering() -> None:
    """Multi-channel Pakistani RSS, sitemap slugs, and site leads cluster into verified verdicts."""
    claim = "Pakistan approved a 1.2 billion dollar IMF disbursement after economic review talks."
    geo_url = "https://www.geo.tv/latest/701001-pakistan-approves-imf-disbursement-review"
    ary_url = "https://arynews.tv/pakistan-approves-imf-disbursement-after-review"
    tribune_url = "https://tribune.com.pk/story/270001/pakistan-imf-disbursement-approved"
    brecorder_url = "https://www.brecorder.com/news/4050001/pakistan-imf-disbursement-approved"
    dunya_url = "https://dunyanews.tv/en/Business/880001-pakistan-imf-disbursement-approved"
    twentyfour_url = (
        "https://www.24newshd.tv/12-Dec-2026/"
        "pakistan-approves-1-2-billion-imf-disbursement-after-review"
    )
    samaa_lead_url = "https://news.google.com/rss/articles/samaa-imf-lead"

    geo_body = (
        "ISLAMABAD: Pakistan approved a 1.2 billion dollar IMF disbursement after completing "
        "economic review talks with international lenders on Saturday."
    )
    ary_body = (
        "Federal finance officials confirmed Pakistan approved a 1.2 billion dollar IMF "
        "disbursement following extensive policy discussions in Washington and Islamabad."
    )
    tribune_body = (
        "After tough macroeconomic negotiations, Pakistan approved a 1.2 billion dollar IMF "
        "disbursement to bolster foreign exchange reserves and stabilize external accounts."
    )
    brecorder_body = (
        "Business Recorder reported that Pakistan approved a 1.2 billion dollar IMF "
        "disbursement after meeting structural fiscal benchmarks during the latest review."
    )
    dunya_body = (
        "Economic authorities announced Pakistan approved a 1.2 billion dollar IMF "
        "disbursement as part of the ongoing Extended Fund Facility program."
    )
    twentyfour_body = (
        "Cabinet sources stated Pakistan approved a 1.2 billion dollar IMF disbursement "
        "following positive assessments of revenue collection and energy reforms."
    )
    samaa_desc = (
        "Samaa TV correspondent reports Pakistan approved a 1.2 billion dollar IMF "
        "disbursement after concluding quarterly review talks."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if url == "https://www.geo.tv/rss/1/1":
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    "<title>Pakistan approves 1.2 billion dollar IMF disbursement</title>"
                    f"<link>{geo_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate>"
                    f"<description>{geo_body}</description>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://arynews.tv/feed":
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    "<title>Pakistan approves IMF disbursement after economic review talks</title>"
                    f"<link>{ary_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:05:00 GMT</pubDate>"
                    f"<description>{ary_body}</description>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://tribune.com.pk/feed/pakistan":
            return httpx.Response(
                200,
                text=(
                    '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
                    "<channel><item>"
                    "<title>IMF disbursement approved by Pakistan after review talks</title>"
                    f"<link>{tribune_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:10:00 GMT</pubDate>"
                    f"<content:encoded><![CDATA[<p>{tribune_body}</p>]]></content:encoded>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://www.brecorder.com/feeds/pakistan":
            return httpx.Response(
                200,
                text=(
                    '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
                    "<channel><item>"
                    "<title>Pakistan clears 1.2 billion dollar IMF disbursement deal</title>"
                    f"<link>{brecorder_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:15:00 GMT</pubDate>"
                    f"<content:encoded><![CDATA[<p>{brecorder_body}</p>]]></content:encoded>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://dunyanews.tv/sitemap.xml":
            return httpx.Response(
                200,
                text=(
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
                    'xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">'
                    "<url><loc>https://dunyanews.tv/live/</loc></url>"
                    "<url><loc>https://dunyanews.tv/ur/123</loc><news:news>"
                    "<news:language>ur</news:language><news:title>Urdu item</news:title>"
                    "</news:news></url>"
                    f"<url><loc>{dunya_url}</loc><news:news>"
                    "<news:language>en</news:language>"
                    "<news:publication_date>2026-12-12T10:20:00Z</news:publication_date>"
                    "<news:title>Pakistan approves IMF disbursement after economic review"
                    "</news:title></news:news></url>"
                    "</urlset>"
                ),
            )
        if url == "https://www.24newshd.tv/sitemap_news.xml":
            return httpx.Response(
                200,
                text=(
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                    f"<url><loc>{twentyfour_url}</loc>"
                    "<lastmod>2026-12-12T10:25:00Z</lastmod></url>"
                    "</urlset>"
                ),
            )
        if "news.google.com/rss/search" in url and "site:samaa.tv" in url:
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    "<title>Pakistan approves IMF disbursement after review - Samaa TV</title>"
                    f"<link>{samaa_lead_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:30:00 GMT</pubDate>"
                    '<source url="https://www.samaa.tv">Samaa TV</source>'
                    f"<description>{samaa_desc}</description>"
                    "</item></channel></rss>"
                ),
            )
        if url == geo_url:
            return httpx.Response(
                200,
                html=f'<html><body><div class="story-area"><p>{geo_body}</p></div></body></html>',
            )
        if url == ary_url:
            return httpx.Response(
                200,
                html=(
                    f'<html><body><div class="main-content"><p>{ary_body}</p></div></body></html>'
                ),
            )
        if url == tribune_url:
            return httpx.Response(
                200,
                html=(
                    f'<html><body><div class="storypage"><p>{tribune_body}</p></div></body></html>'
                ),
            )
        if url == brecorder_url:
            return httpx.Response(403, text="Forbidden")
        if url == dunya_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="article__data">'
                    f"<p>{dunya_body}</p></div></body></html>"
                ),
            )
        if url == twentyfour_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="entry-content">'
                    f"<p>{twentyfour_body}</p></div></body></html>"
                ),
            )
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def public_addr(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    class _ImfEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [
                [0.99, 0.14]
                if ("imf" in item.lower() or "disbursement" in item.lower())
                else [0.0, 1.0]
                for item in texts
            ]

    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=public_addr
        ),
        sentence_embedder=_ImfEmbedder(),
    )
    verification = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_open_news_rag=True,
        client_factory=client,
        sentence_embedder=_ImfEmbedder(),  # type: ignore[arg-type]
        publisher_scraper=scraper,
    )
    result = verification.verify(text=claim, include_title_as_claim=False)

    sources = {art.source_name for art in result.news_coverage.articles}
    assert {
        "Geo News",
        "ARY News",
        "The Express Tribune",
        "Business Recorder",
        "Dunya News",
        "24 News HD",
        "Samaa TV",
    } <= sources
    assert result.overall_verdict == "supported"
    assert result.event_clusters
    assert result.event_clusters[0].source_count >= 5
    assert "Business Recorder" in result.event_clusters[0].publishers


def test_urdu_channels_translate_and_cluster_with_english_outlets() -> None:
    """Urdu Pakistani feeds and Urdu claims translate cleanly to cluster with English outlets."""
    from ai.nlp.inference.urdu_translator import contains_urdu_script

    assert contains_urdu_script("خیبر پختونخوا میں اسکولوں کی تعطیلات کا اعلان")
    assert not contains_urdu_script("KP announces winter holidays")

    urdu_claim = "خیبر پختونخوا حکومت نے دسمبر 2026 میں اسکولوں کی سردیوں کی تعطیلات کا اعلان کیا۔"
    dawn_en_url = "https://www.dawn.com/news/2050900/kp-announces-winter-vacations"
    hum_ur_url = "https://www.humnews.pk/news/1000600/"
    express_ur_url = "https://www.express.pk/story/2849200/kp-winter-vacations"
    dawn_ur_url = "https://www.dawnnews.tv/news/1234567/kp-winter-holidays"

    hum_ur_body = (
        "صوبائی محکمہ تعلیم نے دسمبر 2026 میں تمام اسکولوں کے لیے "
        "سردیوں کی تعطیلات کا نوٹیفکیشن جاری کیا۔"
    )
    express_ur_body = (
        "ایکسپریس نیوز کے مطابق خیبر پختونخوا کے تمام سرکاری و نجی اسکول "
        "دسمبر 2026 میں بند رہیں گے۔"
    )
    dawn_ur_body = (
        "ڈان نیوز کے مطابق صوبائی حکومت نے دسمبر 2026 میں سردیوں کی چھٹیوں کا اعلان کر دیا"
    )
    hum_ur_title = "خیبر پختونخوا میں اسکولوں کی سردیوں کی تعطیلات کا اعلان"
    express_ur_title = "کے پی حکومت کا دسمبر 2026 میں اسکول بند رکھنے کا فیصلہ"

    translations = {
        urdu_claim: (
            "Khyber Pakhtunkhwa government announced winter vacations for schools in December 2026."
        ),
        hum_ur_title: "Winter vacations for schools announced in Khyber Pakhtunkhwa",
        hum_ur_body: (
            "Provincial education department notified winter vacations for all schools in "
            "December 2026 across Khyber Pakhtunkhwa."
        ),
        express_ur_title: (
            "KP government decides to observe school winter vacations in December 2026"
        ),
        express_ur_body: (
            "Express News reported all public and private schools in Khyber Pakhtunkhwa will "
            "observe winter vacations in December 2026."
        ),
        dawn_ur_body: (
            "Dawn News Urdu reported the provincial government announced winter vacations in "
            "Khyber Pakhtunkhwa for December 2026."
        ),
    }

    class _FakeUrduTranslator:
        def is_available(self) -> bool:
            return True

        def translate_texts(self, texts: list[str]) -> list[str]:
            return [translations.get(t.strip(), t) for t in texts]

    class _WinterEmbedder:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [
                [0.99, 0.14]
                if ("khyber" in item.lower() or "vacation" in item.lower() or "kp" in item.lower())
                else [0.0, 1.0]
                for item in texts
            ]

    dawn_en_body = (
        "PESHAWAR: Khyber Pakhtunkhwa government announced winter vacations for schools "
        "across the province in December 2026."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if url == "https://www.dawn.com/feeds/pakistan":
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    "<title>KP announces winter vacations for schools in December 2026</title>"
                    f"<link>{dawn_en_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate>"
                    f"<description>{dawn_en_body}</description>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://www.humnews.pk/feeds/pakistan":
            return httpx.Response(
                200,
                text=(
                    '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
                    "<channel><item>"
                    f"<title>{hum_ur_title}</title>"
                    f"<link>{hum_ur_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:10:00 GMT</pubDate>"
                    f"<content:encoded><![CDATA[<p>{hum_ur_body}</p>]]></content:encoded>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://www.express.pk/feed/":
            return httpx.Response(
                200,
                text=(
                    '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
                    "<channel><item>"
                    f"<title>{express_ur_title}</title>"
                    f"<link>{express_ur_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:20:00 GMT</pubDate>"
                    f"<content:encoded><![CDATA[<p>{express_ur_body}</p>]]></content:encoded>"
                    "</item></channel></rss>"
                ),
            )
        if url == "https://www.dawnnews.tv/feeds/pakistan":
            return httpx.Response(
                200,
                text=(
                    "<rss><channel><item>"
                    f"<title>{dawn_ur_body}</title>"
                    f"<link>{dawn_ur_url}</link>"
                    "<pubDate>Sat, 12 Dec 2026 10:30:00 GMT</pubDate>"
                    f"<description>{dawn_ur_body}</description>"
                    "</item></channel></rss>"
                ),
            )
        if url == dawn_en_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="story__content">'
                    f"<p>{dawn_en_body}</p></div></body></html>"
                ),
            )
        if url == hum_ur_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="hum-story-body">'
                    f"<p>{hum_ur_body}</p></div></body></html>"
                ),
            )
        if url == express_ur_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="storypage">'
                    f"<p>{express_ur_body}</p></div></body></html>"
                ),
            )
        if url == dawn_ur_url:
            return httpx.Response(
                200,
                html=(
                    '<html><body><div class="story__content">'
                    f"<p>{dawn_ur_body}</p></div></body></html>"
                ),
            )
        return httpx.Response(404)

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def public_addr(*_args: object) -> list[tuple[object, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    translator = _FakeUrduTranslator()
    embedder = _WinterEmbedder()
    scraper = PublisherNewsScraper(
        timeout_seconds=2,
        client_factory=client,
        article_fetcher=UrlFetcherService(
            max_images_to_inspect=0, client_factory=client, resolver=public_addr
        ),
        sentence_embedder=embedder,
        urdu_translator=translator,
    )
    verification = EvidenceVerificationService(
        enable_claimbuster=False,
        enable_google_fact_check=False,
        enable_newsapi=False,
        enable_open_news_rag=True,
        client_factory=client,
        sentence_embedder=embedder,  # type: ignore[arg-type]
        urdu_translator=translator,
        publisher_scraper=scraper,
    )
    result = verification.verify(text=urdu_claim, include_title_as_claim=False)

    sources = {art.source_name for art in result.news_coverage.articles}
    assert {"Dawn", "Hum News", "Express News", "Dawn News Urdu"} <= sources
    assert result.overall_verdict == "supported"
    assert result.event_clusters
    assert result.event_clusters[0].source_count >= 4
    assert {"Dawn", "Hum News", "Express News", "Dawn News Urdu"} <= set(
        result.event_clusters[0].publishers
    )
