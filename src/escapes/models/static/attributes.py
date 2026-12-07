from infrasys import SupplementalAttribute

from escapes.models.static.named_tuples import GeoLocation


class GeographicInfo(SupplementalAttribute):
    """Supplemental attribute that captures location."""

    geo_json: GeoLocation

    @classmethod
    def example(cls) -> "GeographicInfo":
        return GeographicInfo(
            geo_json=GeoLocation(coordinates=[10.5, -100], type="Point"),
        )

