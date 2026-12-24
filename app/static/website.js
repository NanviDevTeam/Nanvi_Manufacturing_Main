/**
 * Nanvi Manufacturing AI — Enterprise Website Logic
 * Handles video backgrounds, navigation state, interactive showcase, modals, and login bridge.
 */

(function () {
  "use strict";

  // 1. Video Background Initialization & Observer (lazy-loaded only in website mode)
  let _videosInitialized = false;
  let _vidObserver = null;

  function pauseWebsiteVideos() {
    document.querySelectorAll(".site-bg-video").forEach((v) => {
      try {
        if (!v.paused) v.pause();
      } catch {}
    });
  }

  function initVideoBackgrounds() {
    if (!document.body.classList.contains("website-mode")) {
      pauseWebsiteVideos();
      return;
    }
    const cfg = window.NANVI_MEDIA_CONFIG || {};

    const videoBindings = [
      { id: "heroVideo", data: cfg.hero },
      { id: "introVideo", data: cfg.engineeringDrawing },
      { id: "workflowVideo", data: cfg.manufacturingWorkflow },
      { id: "ctaVideo", data: cfg.closingCta }
    ];

    const ensureSeamlessLoop = (vid) => {
      if (!vid || vid.dataset.loopBound) return;
      vid.dataset.loopBound = "1";
      let jumping = false;
      const restartFromStart = () => {
        if (jumping || !document.body.classList.contains("website-mode")) return;
        jumping = true;
        try {
          vid.currentTime = 0;
        } catch {}
        vid.play().catch(() => {});
        setTimeout(() => { jumping = false; }, 350);
      };
      vid.addEventListener("ended", restartFromStart);
      vid.addEventListener("timeupdate", () => {
        if (vid.duration && Number.isFinite(vid.duration) && vid.currentTime >= vid.duration - 0.12) {
          restartFromStart();
        }
      });
    };

    videoBindings.forEach(({ id, data }) => {
      const vid = document.getElementById(id);
      if (!vid) return;

      if (data?.poster && !vid.poster) vid.poster = data.poster;
      const targetSrc = data?.src || vid.dataset.src || "";
      const curSrc = vid.querySelector("source")?.getAttribute("src") || vid.getAttribute("src") || "";
      if (targetSrc && curSrc !== targetSrc) {
        vid.innerHTML = `<source src="${targetSrc}" type="${data?.type || 'video/mp4'}"/>`;
        vid.preload = "metadata";
        vid.load();
      }

      vid.muted = true;
      vid.playsInline = true;
      vid.loop = true;
      vid.setAttribute("loop", "");
      ensureSeamlessLoop(vid);

      const playPromise = vid.play();
      if (playPromise !== undefined) {
        playPromise.catch(() => {
          vid.classList.add("video-fallback-active");
        });
      }
    });

    if (!_videosInitialized) {
      _videosInitialized = true;
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden && document.body.classList.contains("website-mode")) {
          document.querySelectorAll(".site-bg-video").forEach((v) => {
            if (v.paused && !v.classList.contains("video-fallback-active")) {
              v.play().catch(() => {});
            }
          });
        }
      });

      // IntersectionObserver to pause offscreen videos (preserves CPU/battery)
      if ("IntersectionObserver" in window) {
        _vidObserver = new IntersectionObserver((entries) => {
          if (!document.body.classList.contains("website-mode")) return;
          entries.forEach((entry) => {
            const video = entry.target;
            if (entry.isIntersecting) {
              if (video.paused && !video.classList.contains("video-fallback-active")) {
                video.play().catch(() => {});
              }
            } else {
              if (!video.paused) {
                video.pause();
              }
            }
          });
        }, { threshold: 0.15 });

        document.querySelectorAll(".site-bg-video").forEach((v) => _vidObserver.observe(v));
      }
    }
  }

  // 2. Navigation Bar Scroll & Active Link Tracking
  function initNavigation() {
    const nav = document.getElementById("siteNav");
    const mobileToggle = document.getElementById("mobileToggle");
    const mobileMenu = document.getElementById("mobileMenu");
    const navLinks = document.querySelectorAll(".nav-link");

    // Scroll state
    const onScroll = () => {
      if (!nav) return;
      if (window.scrollY > 40) {
        nav.classList.add("scrolled");
      } else {
        nav.classList.remove("scrolled");
      }
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // Mobile menu toggle
    if (mobileToggle && mobileMenu) {
      mobileToggle.addEventListener("click", () => {
        const isOpen = mobileMenu.classList.toggle("open");
        mobileToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });

      // Close mobile menu when clicking a link
      mobileMenu.querySelectorAll("a").forEach((lnk) => {
        lnk.addEventListener("click", () => {
          mobileMenu.classList.remove("open");
        });
      });
    }

    // Active Section Tracking
    if ("IntersectionObserver" in window) {
      const sections = document.querySelectorAll("section[id]");
      const navObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.getAttribute("id");
            navLinks.forEach((link) => {
              if (link.getAttribute("href") === `#${id}`) {
                link.classList.add("active");
              } else {
                link.classList.remove("active");
              }
            });
          }
        });
      }, { rootMargin: "-30% 0px -60% 0px" });

      sections.forEach((sec) => navObserver.observe(sec));
    }
  }

  // 3. Modals (Contact, Privacy, Terms)
  function initModals() {
    const contactModal = document.getElementById("contactModal");
    const policyModal = document.getElementById("policyModal");
    const termsModal = document.getElementById("termsModal");

    window.openContactModal = () => {
      if (contactModal) contactModal.classList.add("open");
    };

    window.closeContactModal = () => {
      if (contactModal) contactModal.classList.remove("open");
    };

    window.openPolicyModal = () => {
      if (policyModal) policyModal.classList.add("open");
    };

    window.closePolicyModal = () => {
      if (policyModal) policyModal.classList.remove("open");
    };

    window.openTermsModal = () => {
      if (termsModal) termsModal.classList.add("open");
    };

    window.closeTermsModal = () => {
      if (termsModal) termsModal.classList.remove("open");
    };

    // Close on overlay click
    [contactModal, policyModal, termsModal].forEach((modal) => {
      if (!modal) return;
      modal.addEventListener("click", (e) => {
        if (e.target === modal) {
          modal.classList.remove("open");
        }
      });
    });

    // Contact Form Submission Handler
    const contactForm = document.getElementById("enterpriseContactForm");
    if (contactForm) {
      contactForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const submitBtn = contactForm.querySelector('button[type="submit"]');
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Transmitting Request...";
        }

        setTimeout(() => {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = "Request Sent Successfully";
          }
          if (window.toast) {
            window.toast("Thank you for your inquiry. A Nanvi solutions engineer will contact you shortly.");
          } else {
            alert("Thank you for your inquiry. A Nanvi solutions engineer will contact you shortly.");
          }
          setTimeout(() => {
            window.closeContactModal();
            contactForm.reset();
            if (submitBtn) submitBtn.textContent = "Send Engineering Inquiry";
          }, 1200);
        }, 800);
      });
    }
  }

  // 5. Routing Bridge between Website, Auth Gateway, and Dashboard
  function initRoutingBridge() {
    function navigateTo(path, updateHistory = true) {
      if (updateHistory) {
        history.pushState(null, "", path);
      }

      const hasToken = !!(
        sessionStorage.getItem("nanvi_session_token") ||
        localStorage.getItem("nanvi_session_token")
      );
      const hasUser = !!(
        sessionStorage.getItem("nanvi_auth_user") ||
        localStorage.getItem("nanvi_current_user")
      );
      const hasAuth = hasToken && hasUser;

      if (path === "/login") {
        if (hasAuth) {
          navigateTo("/dashboard", true);
          return;
        }
        document.body.classList.remove("website-mode");
        document.body.classList.add("auth-mode");
        pauseWebsiteVideos();
        if (window.setLockedUI) window.setLockedUI();
      } else if (path === "/dashboard") {
        if (!hasAuth) {
          navigateTo("/login", true);
          return;
        }
        document.body.classList.remove("website-mode");
        document.body.classList.remove("auth-mode");
        pauseWebsiteVideos();
        if (window.setUnlockedUI) window.setUnlockedUI();
      } else {
        // Public website mode for /, /platform, /capabilities, /about, /contact, etc.
        document.body.classList.add("website-mode");
        document.body.classList.remove("auth-mode");
        initVideoBackgrounds();

        // Anchor scroll if subpath
        const sectionMap = {
          "/platform": "introducing",
          "/capabilities": "capabilities",
          "/workflow": "workflow",
          "/industries": "industries",
          "/about": "why-nanvi",
          "/contact": "cta"
        };
        const secId = sectionMap[path];
        if (secId) {
          const el = document.getElementById(secId);
          if (el) el.scrollIntoView({ behavior: "smooth" });
        }
      }
    }

    // Expose global navigator
    window.nanviNavigate = navigateTo;

    // Handle Login and Platform access buttons
    document.querySelectorAll('[data-nav-target="login"]').forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo("/login");
      });
    });

    document.querySelectorAll('[data-nav-target="platform"]').forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        const hasToken = !!(
          sessionStorage.getItem("nanvi_session_token") ||
          localStorage.getItem("nanvi_session_token")
        );
        const hasUser = !!(
          sessionStorage.getItem("nanvi_auth_user") ||
          localStorage.getItem("nanvi_current_user")
        );
        const hasAuth = hasToken && hasUser;
        if (hasAuth) {
          navigateTo("/dashboard");
        } else {
          navigateTo("/login");
        }
      });
    });

    document.querySelectorAll('[data-nav-target="website"]').forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo("/");
      });
    });

    // Popstate listener (browser back/forward)
    window.addEventListener("popstate", () => {
      navigateTo(window.location.pathname, false);
    });

    // Initial check on load
    navigateTo(window.location.pathname, false);
  }

  // Initialize all components once DOM is ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      initNavigation();
      initModals();
      initRoutingBridge();
    });
  } else {
    initNavigation();
    initModals();
    initRoutingBridge();
  }
})();
