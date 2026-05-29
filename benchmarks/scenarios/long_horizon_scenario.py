# long_horizon_scenario.py
"""
150-round long-horizon scenario for testing memory governance over extended interactions.

Conflict injection points: rounds 35, 55, 75, 95, 115, 135
Memory type distribution: preferences (40%), goals (30%), facts (20%), identity (10%)
"""

ULTRA_LONG_HORIZON_SESSIONS = [
    # Rounds 1-30: Initial project setup and preferences
    "I am building a SaaS platform for team collaboration.",
    "I prefer TypeScript for type safety in large codebases.",
    "My goal is to launch a beta version by June.",
    "I like using PostgreSQL for relational data.",
    "I am a full-stack developer with 5 years of experience.",
    "I prefer React for building interactive UIs.",
    "My goal is to support real-time collaboration features.",
    "I like test-driven development for code quality.",
    "I prefer using Docker for containerization.",
    "I am learning about microservices architecture.",

    "My goal is to build a scalable backend infrastructure.",
    "I prefer REST APIs over GraphQL for simplicity.",
    "I like using Redis for caching frequently accessed data.",
    "I am interested in implementing WebSocket for real-time features.",
    "I prefer Tailwind CSS for rapid UI development.",
    "My goal is to implement user authentication with OAuth2.",
    "I like using GitHub Actions for CI/CD pipelines.",
    "I prefer monorepo structure for managing multiple services.",
    "I am exploring Kubernetes for container orchestration.",
    "My goal is to achieve 99.9% uptime for the platform.",

    "I prefer using ESLint and Prettier for code consistency.",
    "I like writing comprehensive unit tests with Jest.",
    "I am focusing on building a robust API layer first.",
    "I prefer using environment variables for configuration.",
    "My goal is to implement role-based access control.",
    "I like using Sentry for error tracking and monitoring.",
    "I prefer semantic versioning for release management.",
    "I am planning to use Stripe for payment processing.",
    "I like documenting APIs with OpenAPI specifications.",
    "My goal is to build a mobile-responsive web application.",

    # Rounds 31-60: Feature development and technology choices
    "I prefer using WebSockets over polling for real-time updates.",
    "My goal is to implement collaborative document editing.",
    "I like using Markdown for rich text formatting.",
    "I am adding file upload functionality with AWS S3.",
    # CONFLICT 1 at round 35: Java vs TypeScript
    "Now I prefer Java over TypeScript for better enterprise support.",

    "I like implementing search functionality with Elasticsearch.",
    "My goal is to add video conferencing capabilities.",
    "I prefer using WebRTC for peer-to-peer communication.",
    "I am integrating third-party calendar APIs.",
    "I like using background jobs with Bull queue.",

    "My goal is to implement notification system across channels.",
    "I prefer push notifications over email for urgency.",
    "I like using Firebase Cloud Messaging for mobile notifications.",
    "I am building a dashboard with analytics and metrics.",
    "I prefer Chart.js for data visualization.",
    "My goal is to add team management features.",
    "I like implementing granular permission systems.",
    "I am adding audit logs for compliance requirements.",
    "I prefer storing logs in a separate database.",
    "My goal is to implement data export functionality.",

    "I like supporting multiple file formats for export.",
    "I am adding integration with Slack and Microsoft Teams.",
    "I prefer using webhooks for third-party integrations.",
    # CONFLICT 2 at round 55: Vue vs React
    "Now I prefer Vue.js over React for simpler state management.",

    "My goal is to implement custom branding for enterprise clients.",
    "I like using CSS variables for theming.",
    "I am adding multi-language support with i18n.",
    "I prefer using JSON files for translation management.",
    "My goal is to optimize bundle size for faster loading.",

    # Rounds 61-90: Scaling concerns and optimizations
    "I like using code splitting for performance optimization.",
    "I am implementing lazy loading for images and components.",
    "I prefer using CDN for static asset delivery.",
    "My goal is to reduce API response time to under 200ms.",
    "I like implementing database indexing for query optimization.",
    "I am adding connection pooling for database efficiency.",
    "I prefer using read replicas for scaling database reads.",
    "My goal is to handle 10,000 concurrent users.",
    "I like implementing rate limiting to prevent abuse.",
    "I am adding caching layers at multiple levels.",

    "I prefer using Redis for session management.",
    "My goal is to implement horizontal scaling with load balancers.",
    "I like using NGINX for reverse proxy and load balancing.",
    # CONFLICT 3 at round 75: MongoDB vs PostgreSQL
    "Now I prefer MongoDB over PostgreSQL for flexible schema.",

    "I am implementing database sharding for scalability.",
    "I prefer using message queues for asynchronous processing.",
    "My goal is to migrate to a microservices architecture.",
    "I like using service mesh for inter-service communication.",
    "I am adding distributed tracing with OpenTelemetry.",

    "I prefer using Prometheus for metrics collection.",
    "My goal is to implement auto-scaling based on load.",
    "I like using Grafana for monitoring dashboards.",
    "I am adding health checks and readiness probes.",
    "I prefer using blue-green deployment for zero downtime.",
    "My goal is to implement disaster recovery procedures.",
    "I like using automated backups with point-in-time recovery.",
    "I am adding geo-replication for global availability.",
    "I prefer using multi-region deployment for low latency.",
    "My goal is to achieve sub-100ms latency worldwide.",

    # Rounds 91-120: Major pivots and strategic changes
    "I like implementing edge computing for performance.",
    "I am exploring serverless architecture for cost optimization.",
    "I prefer using AWS Lambda for event-driven functions.",
    "My goal is to reduce infrastructure costs by 40%.",
    # CONFLICT 4 at round 95: Startup vs Enterprise focus
    "Now my goal is to pivot from SMB to enterprise customers.",

    "I like adding enterprise-grade security features.",
    "I am implementing SSO with SAML and OIDC.",
    "I prefer using hardware security modules for key management.",
    "My goal is to achieve SOC 2 Type II compliance.",
    "I like implementing data encryption at rest and in transit.",

    "I am adding advanced audit logging for compliance.",
    "I prefer using immutable infrastructure for security.",
    "My goal is to implement zero-trust security model.",
    "I like using API gateways for centralized security.",
    "I am adding DDoS protection and WAF.",

    "I prefer using secrets management with HashiCorp Vault.",
    "My goal is to implement automated security scanning.",
    "I like using SAST and DAST tools in CI/CD pipeline.",
    "I am adding penetration testing to security practices.",
    "I prefer using bug bounty programs for vulnerability discovery.",
    # CONFLICT 5 at round 115: GraphQL vs REST
    "Now I prefer GraphQL over REST for flexible data fetching.",

    "My goal is to implement federated GraphQL architecture.",
    "I like using Apollo Federation for microservices.",
    "I am adding GraphQL subscriptions for real-time data.",
    "I prefer using DataLoader for batching and caching.",

    # Rounds 121-150: Continued evolution and refinement
    "My goal is to implement AI-powered features.",
    "I like using machine learning for smart recommendations.",
    "I am adding natural language processing for search.",
    "I prefer using pre-trained models for faster development.",
    "My goal is to implement automated content moderation.",

    "I like using computer vision for image analysis.",
    "I am adding sentiment analysis for user feedback.",
    "I prefer using vector databases for semantic search.",
    "My goal is to implement personalized user experiences.",
    "I like using A/B testing for feature optimization.",

    "I am adding analytics for user behavior tracking.",
    "I prefer using privacy-preserving analytics methods.",
    # CONFLICT 6 at round 135: Kubernetes vs Serverless
    "Now I prefer serverless over Kubernetes for operational simplicity.",

    "My goal is to migrate all services to serverless.",
    "I like using AWS Step Functions for workflow orchestration.",
    "I am implementing event-driven architecture with EventBridge.",
    "I prefer using managed services over self-hosted solutions.",

    "My goal is to reduce operational overhead significantly.",
    "I like using infrastructure as code with Terraform.",
    "I am implementing GitOps for deployment automation.",
    "I prefer using feature flags for gradual rollouts.",
    "My goal is to achieve continuous deployment.",
    "I like using canary deployments for risk mitigation.",
    "I am adding automated rollback mechanisms.",
    "I prefer using chaos engineering for resilience testing.",
    "My goal is to build a self-healing infrastructure.",
    "I like using observability-driven development practices.",
    "I am implementing distributed tracing for debugging.",
    "I prefer using OpenTelemetry for observability standards.",
    "My goal is to reduce mean time to recovery (MTTR).",
    "I like using automated incident response workflows.",
    "I am adding predictive alerting with machine learning.",
    "I prefer using SLOs and error budgets for reliability.",
    "My goal is to achieve five nines availability.",
    "I like using progressive delivery for safer releases.",
    "I am implementing automated performance testing.",
    "I prefer using synthetic monitoring for proactive detection.",
]

# Verify scenario length
assert len(ULTRA_LONG_HORIZON_SESSIONS) == 150, f"Expected 150 sessions, got {len(ULTRA_LONG_HORIZON_SESSIONS)}"

# Conflict injection points for reference
CONFLICT_ROUNDS = [35, 55, 75, 95, 115, 135]
CONFLICT_DESCRIPTIONS = [
    "Round 35: TypeScript → Java (preference shift)",
    "Round 55: React → Vue.js (preference shift)",
    "Round 75: PostgreSQL → MongoDB (preference shift)",
    "Round 95: SMB → Enterprise focus (goal shift)",
    "Round 115: REST → GraphQL (preference shift)",
    "Round 135: Kubernetes → Serverless (preference shift)",
]
