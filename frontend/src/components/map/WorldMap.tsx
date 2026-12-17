import { Browser, CRS, divIcon, latLngBounds, type LatLngTuple } from "leaflet";
import { LocateFixed } from "lucide-react";
import { useEffect } from "react";
import { GeoJSON, MapContainer, Polyline, Marker, useMap } from "react-leaflet";
import countries from "../../assets/world-countries.geojson?raw";

// Generalized Natural Earth outlines for the global view and the tile fallback.
const boundaries = JSON.parse(countries);
const extent = latLngBounds([-56, -175], [82, 180]);
const grid: LatLngTuple[][] = [];
for (let lon = -180; lon <= 180; lon += 30)
  grid.push([
    [-90, lon],
    [90, lon],
  ]);
for (let lat = -60; lat <= 90; lat += 30)
  grid.push([
    [lat, -180],
    [lat, 180],
  ]);

const labels: [string, LatLngTuple][] = [
  ["North America", [49, -105]],
  ["South America", [-12, -60]],
  ["Europe", [53, 22]],
  ["Africa", [10, 18]],
  ["Asia", [45, 95]],
  ["Oceania", [-24, 138]],
];

export function CountryLayer() {
  if (!Browser.svg) return null;
  return (
    <GeoJSON
      data={boundaries}
      style={{ className: "gm-country", weight: 0.8, fillOpacity: 1 }}
      attribution='<a href="https://www.naturalearthdata.com/">Natural Earth</a>'
      onEachFeature={(feature, layer) => {
        const name = document.createElement("span");
        name.textContent = feature.properties.name;
        layer.bindTooltip(name, {
          sticky: true,
          className: "gm-country-name",
          direction: "top",
        });
      }}
    />
  );
}

function WorldControls() {
  const map = useMap();
  useEffect(() => {
    function fit() {
      map.invalidateSize({ animate: false });
      const size = map.getSize();
      if (size.x && size.y) {
        map.setMinZoom(-1);
        map.fitBounds(extent, { animate: false, padding: [12, 10] });
        map.setMinZoom(map.getZoom());
      }
    }
    fit();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(fit);
    observer.observe(map.getContainer());
    return () => observer.disconnect();
  }, [map]);
  return (
    <button
      type="button"
      className="gm-restore"
      aria-label="Reset world view"
      title="Reset world view"
      onDoubleClick={(event) => event.stopPropagation()}
      onClick={() => map.fitBounds(extent, { padding: [12, 10] })}
    >
      <LocateFixed size={18} />
    </button>
  );
}

export function WorldMap() {
  return (
    <div className="gm-world" role="region" aria-label="World map">
      <MapContainer
        center={[12, 0]}
        zoom={0}
        crs={CRS.EPSG4326}
        zoomSnap={0.05}
        minZoom={-1}
        maxZoom={5}
        scrollWheelZoom={false}
        maxBounds={[
          [-90, -180],
          [90, 180],
        ]}
        maxBoundsViscosity={1}
      >
        <WorldControls />
        {Browser.svg && (
          <Polyline
            positions={grid}
            pathOptions={{
              className: "gm-grid",
              weight: 1,
              interactive: false,
            }}
          />
        )}
        <CountryLayer />
        {labels.map(([name, position]) => (
          <Marker
            key={name}
            position={position}
            interactive={false}
            keyboard={false}
            icon={divIcon({
              className: "gm-continent",
              html: name,
              iconSize: [140, 18],
            })}
          />
        ))}
      </MapContainer>
    </div>
  );
}
