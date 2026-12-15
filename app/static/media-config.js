/**
 * Nanvi Manufacturing AI — Enterprise Media Configuration
 *
 * Update or remap video sources, formats, and fallback poster frames.
 * The website automatically consumes this configuration and handles lazy loading,
 * graceful fallback, autoplay policies, and responsive scaling.
 */
window.NANVI_MEDIA_CONFIG = {
  // Hero Section background video
  hero: {
    src: "/static/media/precision-machining.mp4",
    type: "video/mp4",
    poster: "/static/media/hero-poster.jpg",
    alt: "Precision CMM metrology probing and CNC manufacturing showcase"
  },

  // Section 2 / Engineering Drawing Intelligence video
  engineeringDrawing: {
    src: "/static/media/engineering-drawing.mp4",
    type: "video/mp4",
    poster: "/static/media/engineering-poster.jpg",
    alt: "Neural CAD feature extraction and mechanical drawing intelligence"
  },

  // Section 4 / Manufacturing Workflow video
  manufacturingWorkflow: {
    src: "/static/media/manufacturing-process.mp4",
    type: "video/mp4",
    poster: "/static/media/hero-poster.jpg",
    alt: "Industrial multi-axis machining and automated quality inspection"
  },

  // Section 8 / Closing CTA video
  closingCta: {
    src: "/static/media/closing-industrial.mp4",
    type: "video/mp4",
    poster: "/static/media/closing-poster.jpg",
    alt: "Enterprise precision engineering and drawing-to-inspection pipeline"
  },

  // Showcase and Engineering Visual Assets
  visuals: {
    logo: "/static/nanvi_logo.png",
    originalDrawing: "/static/media/precision-drawing-original.png",
    balloonedOverlay: "/static/media/precision-ballooned-overlay.png",
    reprojection3D: "/static/media/precision-3d-reprojection.png",
    sampleShaftPin: "/static/media/showcase-shaft-pin.png",
    sampleBlockInches: "/static/media/showcase-machined-block.webp"
  }
};
